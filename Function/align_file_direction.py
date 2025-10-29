import os
import numpy as np
import trimesh
from pathlib import Path

# 自动确定项目根路径
def get_project_root():
    # 尝试多个可能的项目根路径
    possible_roots = [
        '/root/autodl-tmp/zac/ToothSeg',  # 云服务器路径
        os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))  # 相对路径（适应任何环境）
    ]
    
    for root in possible_roots:
        if os.path.exists(os.path.join(root, 'ToothGroupNetwork-main')):
            return root
    
    # 如果找不到标准项目结构，使用脚本所在目录的父目录
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# 获取项目根路径
PROJECT_ROOT = get_project_root()
print(f"确定项目根路径: {PROJECT_ROOT}")

# 设置路径 - 使用项目根路径构建相对路径
REFERENCE_OBJ_PATH = os.path.join(PROJECT_ROOT, 'Input', 'DirectionReferenceFile', 'ORDHT9TX_lower.obj')
CONVERTED_OBJ_DIR = os.path.join(PROJECT_ROOT, 'ConvertedOBJ')
ALIGNED_MESHES_DIR = os.path.join(PROJECT_ROOT, 'AlignedMeshes')

print(f"参考文件路径: {REFERENCE_OBJ_PATH}")
print(f"输入目录: {CONVERTED_OBJ_DIR}")
print(f"输出目录: {ALIGNED_MESHES_DIR}")

# 创建输出目录
Path(ALIGNED_MESHES_DIR).mkdir(parents=True, exist_ok=True)

def load_mesh(file_path):
    """加载OBJ网格文件"""
    try:
        return trimesh.load(file_path, file_type='obj')
    except Exception as e:
        print(f"加载网格文件失败 {file_path}: {e}")
        return None

def get_principal_axes(mesh):
    """计算网格的主轴方向(主成分分析)"""
    if not mesh or not hasattr(mesh, 'vertices'):
        return None

    # 计算顶点的协方差矩阵
    vertices = mesh.vertices - mesh.centroid
    covariance = np.cov(vertices.T)
    
    # 计算特征值和特征向量
    eigenvalues, eigenvectors = np.linalg.eig(covariance)
    
    # 按特征值排序，得到主轴方向
    sorted_indices = np.argsort(eigenvalues)[::-1]
    return eigenvectors[:, sorted_indices]

def get_jaw_type(filename):
    """从文件名中识别上下颌类型"""
    filename_lower = filename.lower()
    if "upper" in filename_lower:
        return "upper"
    elif "lower" in filename_lower:
        return "lower"
    return None

def align_mesh_to_reference(target_mesh, reference_mesh, filename):
    """将目标网格与参考网格的坐标轴对齐"""
    # 检查是否为upper jaw
    jaw_type = get_jaw_type(filename)
    
    # 先创建网格副本
    aligned_mesh = target_mesh.copy()
    
    # 如果是上颚，先进行z轴反转
    if jaw_type == "upper":
        print(f"对{filename}先进行z轴对称处理")
        aligned_mesh.vertices[:, 2] = -aligned_mesh.vertices[:, 2]
        
        # 反转所有面的方向，这会改变法线方向
        if hasattr(aligned_mesh, 'faces') and aligned_mesh.faces is not None:
            # 反转每个面的顶点顺序
            aligned_mesh.faces = np.flip(aligned_mesh.faces, axis=1)
        
        # 强制重新计算法线以确保一致性 - 使用trimesh正确的方法
        if hasattr(aligned_mesh, 'update_normals'):
            aligned_mesh.update_normals()
        else:
            # 如果没有update_normals方法，尝试删除现有的法线缓存，让trimesh在需要时重新计算
            if hasattr(aligned_mesh, '_face_normals'):
                delattr(aligned_mesh, '_face_normals')
            if hasattr(aligned_mesh, '_vertex_normals'):
                delattr(aligned_mesh, '_vertex_normals')
    
    # 获取两个网格的主轴
    target_axes = get_principal_axes(aligned_mesh)  # 使用可能已经反转过的网格
    reference_axes = get_principal_axes(reference_mesh)

    if target_axes is None or reference_axes is None:
        return None

    # 计算从目标坐标系到参考坐标系的旋转矩阵
    rotation_matrix = reference_axes @ target_axes.T

    # 确保是纯旋转（正交矩阵）
    if np.linalg.det(rotation_matrix) < 0:
        rotation_matrix[:, -1] *= -1

    # 应用旋转
    aligned_mesh.vertices = (aligned_mesh.vertices - aligned_mesh.centroid) @ rotation_matrix.T
    aligned_mesh.vertices += reference_mesh.centroid

    return aligned_mesh

def process_all_files():
    """处理所有OBJ文件并保存对齐后的版本"""
    # 加载参考网格
    reference_mesh = load_mesh(REFERENCE_OBJ_PATH)
    if not reference_mesh:
        print("无法加载参考网格文件，程序终止")
        return

    # 处理ConvertedOBJ目录中的所有OBJ文件
    for filename in os.listdir(CONVERTED_OBJ_DIR):
        if filename.lower().endswith('.obj'):
            input_path = os.path.join(CONVERTED_OBJ_DIR, filename)
            print(f"处理文件: {input_path}")

            # 加载目标网格
            target_mesh = load_mesh(input_path)
            if not target_mesh:
                continue

            # 对齐网格
            aligned_mesh = align_mesh_to_reference(target_mesh, reference_mesh, filename)
            if not aligned_mesh:
                print(f"无法对齐文件: {filename}")
                continue

            # 保存对齐后的网格
            output_path = os.path.join(ALIGNED_MESHES_DIR, filename)
            aligned_mesh.export(output_path, file_type='obj')
            print(f"已保存对齐后的文件: {output_path}")

    print("所有文件处理完成")

if __name__ == '__main__':
    process_all_files()