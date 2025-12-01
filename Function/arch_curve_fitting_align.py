# 基于牙弓曲线拟合的牙齿模型对齐
import open3d as o3d
import numpy as np
from scipy.optimize import curve_fit
def fit_arch_curve(points): 
    """ 
    拟合牙弓曲线为抛物线模型 y = a*x² + b 
    """
    # 提取x-y平面投影点 
    xy_points = points[:, :2] 
    
    # 抛物线拟合函数 
    def parabola(x, a, b): 
        return a * x**2 + b 
    
    # 执行拟合 
    popt, _ = curve_fit(parabola, xy_points[:, 0], xy_points[:, 1]) 
    a, b = popt 
    
    # 计算牙弓曲线的对称轴（x=0）和顶点方向 
    vertex = np.array([0, b, 0]) 
    arch_direction = np.array([0, 1, 0])  # 牙弓凸向（抛物线开口方向） 
    
    return vertex, arch_direction 

def align_by_arch_curve(mesh_path, output_path): 
    """
    基于牙弓曲线拟合的对齐方法 
    """
    # 加载模型 
    mesh = o3d.io.read_triangle_mesh(mesh_path) 
    vertices = np.asarray(mesh.vertices) 
    
    # 中心化 
    centroid = np.mean(vertices, axis=0) 
    centered_vertices = vertices - centroid 
    
    # 拟合牙弓曲线 
    vertex, arch_dir = fit_arch_curve(centered_vertices) 
    
    # 定义目标方向 
    target_arch_dir = np.array([0, -1, 0])  # y轴反方向 
    target_tooth_dir = np.array([0, 0, 1])  # z轴正方向 
    
    # 计算旋转轴和角度（牙弓方向对齐） 
    rotation_axis = np.cross(arch_dir, target_arch_dir) 
    norm = np.linalg.norm(rotation_axis)
    # 添加非零检查，避免除零错误
    if norm > 1e-6:
        rotation_axis = rotation_axis / norm
    else:
        # 如果两个向量几乎平行，使用默认旋转轴
        rotation_axis = np.array([0, 0, 1])
    rotation_angle = np.arccos(np.clip(np.dot(arch_dir, target_arch_dir), -1, 1)) 
    
    # 创建旋转矩阵 
    from scipy.spatial.transform import Rotation as R 
    r = R.from_rotvec(rotation_angle * rotation_axis) 
    rotation_matrix = r.as_matrix() 
    
    # 应用旋转 
    mesh.translate(-centroid) 
    mesh.rotate(rotation_matrix, center=(0, 0, 0)) 
    
    # 二次优化：确保牙齿指向z轴正方向 
    # 提取牙齿咬合面顶点（z值最大的点集） 
    vertices_after_rot = np.asarray(mesh.vertices) 
    occlusal_points = vertices_after_rot[vertices_after_rot[:, 2] > np.percentile(vertices_after_rot[:, 2], 80)] 
    
    # 计算咬合面法向量，添加非空检查
    if len(occlusal_points) > 0:
        occlusal_normal = np.mean(occlusal_points, axis=0)
        norm = np.linalg.norm(occlusal_normal)
        if norm > 1e-6:
            occlusal_normal = occlusal_normal / norm
        else:
            occlusal_normal = np.array([0, 0, 1])
        
        # 微调旋转使咬合面法向量指向z轴正方向 
        fine_rot_axis = np.cross(occlusal_normal, target_tooth_dir)
        norm = np.linalg.norm(fine_rot_axis)
        if norm > 1e-6:
            fine_rot_axis = fine_rot_axis / norm
        else:
            fine_rot_axis = np.array([1, 0, 0])
        fine_rot_angle = np.arccos(np.clip(np.dot(occlusal_normal, target_tooth_dir), -1, 1))
        
        r_fine = R.from_rotvec(fine_rot_angle * fine_rot_axis) 
        fine_rotation_matrix = r_fine.as_matrix() 
        
        mesh.rotate(fine_rotation_matrix, center=(0, 0, 0)) 
    
    # 上述代码已在条件语句中实现，不再需要重复 
    
    # 保存模型 
    o3d.io.write_triangle_mesh(output_path, mesh) 
    print(f"模型已通过牙弓曲线拟合对齐：{output_path}") 
    return mesh 

if __name__ == "__main__":
    import argparse
    
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='基于牙弓曲线拟合的牙齿模型对齐')
    parser.add_argument('--input', type=str, help='输入模型文件路径')
    parser.add_argument('--output', type=str, help='输出对齐后模型文件路径')
    
    # 解析参数
    args = parser.parse_args()
    
    # 如果没有提供参数，可以使用默认示例
    if args.input and args.output:
        # 使用命令行提供的参数
        align_by_arch_curve(args.input, args.output)
    else:
        # 默认使用示例，从项目目录中寻找样本文件
        print("未提供参数，将使用示例文件路径")
        # 这里可以设置为项目中的默认路径，或者提示用户提供参数
        print("使用方法: python arch_curve_fitting_align.py --input <输入文件路径> --output <输出文件路径>")