import numpy as np
import trimesh
import os
import json
import argparse
from scipy.spatial import distance
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA

# 设置路径（云服务器路径）
BASE_DIR = '/root/autodl-tmp/zac/ToothSeg'
INPUT_DIR = os.path.join(BASE_DIR, 'Input')
RESULT_DIR = os.path.join(BASE_DIR, 'ResultJson')
JAWPLANE_DIR = os.path.join(BASE_DIR, 'JawPlaneOutput')

# 确保输出目录存在
os.makedirs(JAWPLANE_DIR, exist_ok=True)

# 牙齿标签映射
tooth_labels = {
    'upper': {
        'central_incisor_left': 11,    # 左中切牙
        'central_incisor_right': 21,   # 右中切牙
        'first_molar_left': 16,        # 左第一磨牙
        'first_molar_right': 26        # 右第一磨牙
    },
    'lower': {
        'central_incisor_left': 17,   # 左中切牙
        'central_incisor_right': 18,  # 右中切牙
        'first_molar_left': 22,       # 左第一磨牙
        'first_molar_right': 27       # 右第一磨牙
    }
}

def load_mesh(file_path):
    """
    加载3D模型文件
    :param file_path: 模型文件路径
    :return: trimesh对象
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    mesh = trimesh.load(file_path)
    print(f"成功加载模型: {file_path}")
    print(f"模型包含 {len(mesh.vertices)} 个顶点和 {len(mesh.faces)} 个面")
    return mesh

def load_segmentation_result(json_path):
    """
    加载分割结果
    :param json_path: 分割结果JSON文件路径
    :return: 顶点标签数组
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"分割结果文件不存在: {json_path}")
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    print(f"正在解析JSON文件: {json_path}")
    
    # 尝试不同的可能的数据格式键名
    possible_keys = ['vertex_labels', 'labels', 'predictions', 'pred', 'segmentation']
    
    for key in possible_keys:
        if key in data:
            labels = np.array(data[key])
            print(f"从键 '{key}' 成功加载分割结果，共 {len(labels)} 个顶点标签")
            return labels
    
    # 检查是否有嵌套结构
    for key, value in data.items():
        if isinstance(value, dict):
            for sub_key in possible_keys:
                if sub_key in value:
                    labels = np.array(value[sub_key])
                    print(f"从嵌套键 '{key}.{sub_key}' 成功加载分割结果，共 {len(labels)} 个顶点标签")
                    return labels
    
    raise ValueError(f"无法在JSON文件中找到有效的分割结果数据")

def determine_jaw_type_from_filename(file_path):
    """
    从文件名中判断是上颌还是下颌
    :param file_path: 文件路径
    :return: 'upper' 或 'lower'
    """
    # 获取文件名（不含扩展名）
    filename = os.path.splitext(os.path.basename(file_path))[0].lower()
    
    # 检查文件名中是否包含特定关键词
    if 'upper' in filename:
        return 'upper'
    elif 'lower' in filename:
        return 'lower'
    else:
        # 如果无法从文件名判断，则返回默认值'upper'
        print("警告：无法从文件名判断上下颌类型，默认使用'upper'")
        return 'upper'

def find_tooth_keypoints(mesh, labels, mesh_path):
    """
    识别左右中切牙和左右第一磨牙的最高点
    :param mesh: 3D模型对象
    :param labels: 顶点标签数组
    :param mesh_path: 模型文件路径
    :return: 三个关键点坐标
    """
    vertices = mesh.vertices
    
    # 确定是上颌还是下颌（从文件名判断）
    jaw_type = determine_jaw_type_from_filename(mesh_path)
    print(f"从文件名判断为{jaw_type}颌模型")
    
    # 显示标签中的唯一值，帮助调试
    unique_labels = np.unique(labels)
    print(f"分割结果中存在的标签值: {sorted(unique_labels)}")
    
    current_labels = tooth_labels[jaw_type]
    print(f"使用的标签映射: {current_labels}")
    
    # 找到左右中切牙的最高点
    left_incisor_vertices = vertices[labels == current_labels['central_incisor_left']]
    right_incisor_vertices = vertices[labels == current_labels['central_incisor_right']]
    
    if len(left_incisor_vertices) == 0 or len(right_incisor_vertices) == 0:
        # 输出更详细的错误信息
        print(f"警告: 找不到中切牙顶点。当前使用的标签: 左中切牙={current_labels['central_incisor_left']}, 右中切牙={current_labels['central_incisor_right']}")
        print(f"请根据上面显示的分割结果中的标签值修改 tooth_labels 字典中的映射")
        raise ValueError("无法找到中切牙顶点，请检查分割结果或更新标签映射")
    
    # 中切牙最高点（假设Y轴朝上）
    left_incisor_highest_idx = np.argmax(left_incisor_vertices[:, 1])
    right_incisor_highest_idx = np.argmax(right_incisor_vertices[:, 1])
    
    left_incisor_highest = left_incisor_vertices[left_incisor_highest_idx]
    right_incisor_highest = right_incisor_vertices[right_incisor_highest_idx]
    
    # 计算中点1
    mid_point = (left_incisor_highest + right_incisor_highest) / 2
    print(f"中切牙中点坐标: {mid_point}")
    
    # 找到左右第一磨牙的最高点
    left_molar_vertices = vertices[labels == current_labels['first_molar_left']]
    right_molar_vertices = vertices[labels == current_labels['first_molar_right']]
    
    if len(left_molar_vertices) == 0 or len(right_molar_vertices) == 0:
        # 输出更详细的错误信息
        print(f"警告: 找不到第一磨牙顶点。当前使用的标签: 左第一磨牙={current_labels['first_molar_left']}, 右第一磨牙={current_labels['first_molar_right']}")
        print(f"请根据上面显示的分割结果中的标签值修改 tooth_labels 字典中的映射")
        raise ValueError("无法找到第一磨牙顶点，请检查分割结果或更新标签映射")
    
    # 第一磨牙最高点
    left_molar_highest_idx = np.argmax(left_molar_vertices[:, 1])
    right_molar_highest_idx = np.argmax(right_molar_vertices[:, 1])
    
    left_molar_highest = left_molar_vertices[left_molar_highest_idx]
    right_molar_highest = right_molar_vertices[right_molar_highest_idx]
    
    print(f"左第一磨牙最高点坐标: {left_molar_highest}")
    print(f"右第一磨牙最高点坐标: {right_molar_highest}")
    
    return mid_point, left_molar_highest, right_molar_highest

def calculate_plane_equation(p1, p2, p3):
    """
    根据三个点计算平面方程 ax + by + cz + d = 0
    :param p1, p2, p3: 三个点的坐标
    :return: 平面系数 [a, b, c, d]
    """
    # 计算两个向量
    v1 = p2 - p1
    v2 = p3 - p1
    
    # 计算法向量（两个向量的叉乘）
    normal = np.cross(v1, v2)
    
    # 归一化法向量
    normal = normal / np.linalg.norm(normal)
    
    # 计算d值
    a, b, c = normal
    d = -np.dot(normal, p1)
    
    print(f"平面方程: {a:.6f}x + {b:.6f}y + {c:.6f}z + {d:.6f} = 0")
    print(f"平面法向量: {normal}")
    
    return a, b, c, d, normal

def project_points_to_plane(points, a, b, c, d, normal):
    """
    将3D点投影到平面上
    :param points: 3D点数组
    :param a, b, c, d: 平面方程系数
    :param normal: 平面法向量
    :return: 投影后的点
    """
    # 计算每个点到平面的距离
    distances = (a * points[:, 0] + b * points[:, 1] + c * points[:, 2] + d) / np.sqrt(a**2 + b**2 + c**2)
    
    # 计算投影点
    projected_points = points - np.outer(distances, normal)
    
    print(f"成功将 {len(points)} 个点投影到平面上")
    return projected_points

def filter_tooth_vertices(vertices, labels):
    """
    筛选出牙列的顶点（非零标签的顶点）
    :param vertices: 所有顶点
    :param labels: 顶点标签
    :return: 牙列顶点
    """
    # 筛选非零标签的顶点（通常零表示非牙齿组织）
    tooth_vertices = vertices[labels != 0]
    print(f"筛选出牙列顶点，共 {len(tooth_vertices)} 个")
    return tooth_vertices

def project_to_2d(projected_points, normal):
    """
    将平面上的点转换为2D坐标
    :param projected_points: 投影到平面上的3D点
    :param normal: 平面法向量
    :return: 2D坐标点
    """
    # 确定两个正交于法向量的基向量
    # 使用PCA方法找到主成分作为坐标轴
    centered_points = projected_points - np.mean(projected_points, axis=0)
    pca = PCA(n_components=2)
    pca.fit(centered_points)
    
    # 获取前两个主成分作为2D坐标系的基
    basis1 = pca.components_[0]
    basis2 = pca.components_[1]
    
    # 投影到这两个基向量上得到2D坐标
    points_2d = np.column_stack([
        np.dot(centered_points, basis1),
        np.dot(centered_points, basis2)
    ])
    
    print(f"成功将投影点转换为2D坐标")
    return points_2d

def generate_projection_image(points_2d, output_path, dpi=300):
    """
    生成投影的二维图像并保存为PNG
    :param points_2d: 2D坐标点
    :param output_path: 输出文件路径
    :param dpi: 图像分辨率
    """
    plt.figure(figsize=(10, 10), dpi=dpi, facecolor='white')
    
    # 使用2D直方图进行密度渲染，呈现灰色效果
    # 首先计算合适的bins数量
    range_x = np.max(points_2d[:, 0]) - np.min(points_2d[:, 0])
    range_y = np.max(points_2d[:, 1]) - np.min(points_2d[:, 1])
    
    # 根据点云密度动态调整bins数量
    bin_count = int(np.sqrt(len(points_2d)) * 0.5)
    bin_count = max(50, min(bin_count, 500))  # 设置合理范围
    
    # 创建2D直方图
    H, xedges, yedges = np.histogram2d(
        points_2d[:, 0], 
        points_2d[:, 1], 
        bins=bin_count,
        density=True
    )
    
    # 使用灰度颜色映射，反向显示（高密度区域更亮）
    plt.imshow(H.T, 
              origin='lower', 
              cmap='gray_r',  # 反向灰度图
              interpolation='bilinear',
              extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]])
    
    # 设置坐标轴范围，使图像居中
    margin = max(range_x, range_y) * 0.1
    x_min, x_max = np.min(points_2d[:, 0]) - margin, np.max(points_2d[:, 0]) + margin
    y_min, y_max = np.min(points_2d[:, 1]) - margin, np.max(points_2d[:, 1]) + margin
    
    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    
    # 设置等比例缩放
    plt.gca().set_aspect('equal', adjustable='box')
    
    # 隐藏坐标轴
    plt.axis('off')
    
    # 保存图像，去除周围空白
    plt.tight_layout(pad=0)
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=dpi, facecolor='white')
    plt.close()
    
    print(f"成功生成二维投影图像并保存到: {output_path}")


def main():
    # 设置命令行参数解析
    parser = argparse.ArgumentParser(description='基于牙齿分割结果生成颌平面投影图像')
    parser.add_argument('--mesh_path', required=True, help='3D模型文件路径')
    parser.add_argument('--json_path', required=True, help='分割结果JSON文件路径')
    parser.add_argument('--dpi', type=int, default=300, help='输出图像分辨率')
    args = parser.parse_args()
    
    print("===== 开始处理 ====")
    print(f"模型文件: {args.mesh_path}")
    print(f"分割结果: {args.json_path}")
    print(f"输出分辨率: {args.dpi} DPI")
    
    try:
        # 验证输入文件是否存在
        if not os.path.isfile(args.mesh_path):
            raise FileNotFoundError(f"3D模型文件不存在: {args.mesh_path}")
        if not os.path.isfile(args.json_path):
            raise FileNotFoundError(f"分割结果文件不存在: {args.json_path}")
        
        # 加载模型
        mesh = load_mesh(args.mesh_path)
        
        # 加载分割结果
        labels = load_segmentation_result(args.json_path)
        
        # 验证顶点和标签数量是否匹配
        if len(labels) != len(mesh.vertices):
            raise ValueError(f"顶点数量与标签数量不匹配: {len(mesh.vertices)}个顶点, {len(labels)}个标签")
        
        # 识别关键点
        p1, p2, p3 = find_tooth_keypoints(mesh, labels, args.mesh_path)
        
        # 生成平面
        a, b, c, d, normal = calculate_plane_equation(p1, p2, p3)
        
        # 筛选出牙列顶点
        tooth_vertices = filter_tooth_vertices(mesh.vertices, labels)
        
        # 投影牙列顶点到平面
        projected_points = project_points_to_plane(tooth_vertices, a, b, c, d, normal)
        
        # 转换为2D坐标
        points_2d = project_to_2d(projected_points, normal)
        
        # 生成输出文件名
        base_filename = os.path.splitext(os.path.basename(args.mesh_path))[0]
        output_path = os.path.join(JAWPLANE_DIR, f'{base_filename}_jawplane.png')
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 生成并保存图像
        generate_projection_image(points_2d, output_path, args.dpi)
        
        print("===== 处理完成 ====")
        print(f"投影图像已保存至: {output_path}")
        
    except FileNotFoundError as e:
        print(f"错误: 文件未找到 - {str(e)}")
        print("请检查文件路径是否正确")
        exit(1)
    except ValueError as e:
        print(f"错误: 数据处理错误 - {str(e)}")
        print("请检查输入文件的格式和内容")
        exit(1)
    except ImportError as e:
        print(f"错误: 缺少必要的依赖库 - {str(e)}")
        print("请运行: pip install numpy trimesh scipy matplotlib sklearn")
        exit(1)
    except Exception as e:
        print(f"错误: 处理过程中发生未知错误 - {str(e)}")
        print("请检查输入文件和系统环境")
        import traceback
        print("详细错误信息:")
        traceback.print_exc()
        exit(1)


if __name__ == '__main__':
    main()