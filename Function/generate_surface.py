import numpy as np
import trimesh
import os
import json
from scipy.spatial import distance
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA

# 设置路径（云服务器路径）
BASE_DIR = '/root/autodl-tmp/zac/ToothSeg'
ALIGNED_MESHES_DIR = os.path.join(BASE_DIR, 'AlignedMeshes')  # 修改为AlignedMeshes目录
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

def project_to_2d(projected_points, normal, projection_type='pca'):
    """
    将平面上的点转换为2D坐标
    :param projected_points: 投影到平面上的3D点
    :param normal: 平面法向量
    :param projection_type: 投影类型：'pca'（主成分分析）或'normal'（法线方向投影）
    :return: 2D坐标点
    """
    centered_points = projected_points - np.mean(projected_points, axis=0)
    
    if projection_type.lower() == 'normal':
        # 法线方向投影：沿着平面法线方向进行投影
        # 生成两个正交于法向量的基向量
        # 选择第一个基向量（与法线正交的任意向量）
        if np.abs(normal[0]) < np.abs(normal[1]):
            # 如果Y或Z分量较大，选择X方向作为参考
            basis1 = np.array([1, 0, 0])
        else:
            # 否则选择Y方向作为参考
            basis1 = np.array([0, 1, 0])
        
        # 确保basis1与法线正交（通过叉乘）
        basis1 = np.cross(normal, basis1)
        basis1 = basis1 / np.linalg.norm(basis1)  # 归一化
        
        # 第二个基向量通过法线和第一个基向量的叉乘获得
        basis2 = np.cross(normal, basis1)
        basis2 = basis2 / np.linalg.norm(basis2)  # 归一化
        
        # 投影到这两个基向量上得到2D坐标
        points_2d = np.column_stack([
            np.dot(centered_points, basis1),
            np.dot(centered_points, basis2)
        ])
        
        print("使用法线方向正交投影")
    else:
        # 默认使用PCA方法
        # 使用PCA方法找到主成分作为坐标轴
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
        print("使用PCA投影方法")
    
    print(f"成功将投影点转换为2D坐标")
    return points_2d

def generate_projection_image(points_2d, output_path, dpi=600, labels=None, vertices=None, highlight_teeth=False):
    """
    生成投影的二维图像并保存为PNG
    :param points_2d: 2D坐标点
    :param output_path: 输出文件路径
    :param dpi: 图像分辨率
    :param labels: 顶点标签数组
    :param vertices: 原始顶点数组
    :param highlight_teeth: 是否加深特定牙齿的颜色
    """
    plt.figure(figsize=(10, 10), dpi=dpi, facecolor='white')
    
    # 计算合适的bins数量
    bin_count = int(np.sqrt(len(points_2d)) * 0.5)
    bin_count = max(50, min(bin_count, 500))  # 设置合理范围
    
    # 定义需要加深颜色的特定牙齿标签
    highlighted_tooth_labels = [14, 15, 16, 17, 24, 25, 26, 27]
    
    if highlight_teeth and labels is not None and vertices is not None:
        # 确保只处理非零标签的顶点（牙齿顶点）
        tooth_mask = labels != 0
        
        # 先创建基础图像（所有牙齿），确保背景一致性
        H_base, xedges, yedges = np.histogram2d(
            points_2d[tooth_mask, 0], 
            points_2d[tooth_mask, 1], 
            bins=bin_count,
            density=True
        )
        
        # 使用反向灰度显示所有牙齿（高密度区域更亮）
        plt.imshow(H_base.T, 
                  origin='lower', 
                  cmap='gray_r', 
                  interpolation='bilinear',
                  extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]])
        
        # 分离需要加深的牙齿顶点
        highlighted_mask = np.isin(labels, highlighted_tooth_labels) & tooth_mask
        
        if np.any(highlighted_mask):
            # 为加深牙齿创建单独的直方图
            H_highlighted, _, _ = np.histogram2d(
                points_2d[highlighted_mask, 0], 
                points_2d[highlighted_mask, 1], 
                bins=bin_count,
                range=[[xedges[0], xedges[-1]], [yedges[0], yedges[-1]]],
                density=True
            )
            
            # 创建一个掩码，只保留有加深牙齿点的区域
            mask = H_highlighted > 0
            
            # 在这些区域上叠加更深的颜色（使用正常灰度使高密度区域更暗）
            # 只在有加深牙齿的区域叠加，避免黑色矩形背景
            plt.imshow(H_highlighted.T, 
                      origin='lower', 
                      cmap='gray',  # 正常灰度（非反向），使高密度区域更暗
                      alpha=0.6,    # 半透明叠加，保持基础图像可见
                      interpolation='bilinear',
                      extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]])
    else:
        # 标准处理：所有点使用相同的灰度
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
    range_x = np.max(points_2d[:, 0]) - np.min(points_2d[:, 0])
    range_y = np.max(points_2d[:, 1]) - np.min(points_2d[:, 1])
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
    if highlight_teeth:
        print(f"已加深标签为 {highlighted_tooth_labels} 的牙齿")


def find_matching_json(base_name, json_folder):
    """
    查找与3D模型匹配的JSON文件
    :param base_name: 模型文件名（不含扩展名）
    :param json_folder: JSON文件夹路径
    :return: 匹配的JSON文件路径，如果未找到则返回None
    """
    # 尝试直接匹配
    for file in os.listdir(json_folder):
        if file.endswith('.json'):
            # 检查文件名是否包含基础文件名
            if base_name.lower() in file.lower():
                return os.path.join(json_folder, file)
    
    # 尝试更宽松的匹配（去掉特殊字符）
    import re
    base_name_clean = re.sub(r'[^a-zA-Z0-9]', '', base_name).lower()
    
    for file in os.listdir(json_folder):
        if file.endswith('.json'):
            file_clean = re.sub(r'[^a-zA-Z0-9]', '', file).lower()
            # 检查清理后的文件名是否包含清理后的基础文件名
            if base_name_clean in file_clean:
                return os.path.join(json_folder, file)
    
    return None

def main():
    print("===== 颌平面投影图像生成工具 =====")
    
    try:
        # 确保输出目录存在
        os.makedirs(JAWPLANE_DIR, exist_ok=True)
        
        # 获取AlignedMeshes目录中的OBJ文件列表
        if not os.path.exists(ALIGNED_MESHES_DIR):
            raise FileNotFoundError(f"AlignedMeshes目录不存在: {ALIGNED_MESHES_DIR}")
        
        obj_files = [f for f in os.listdir(ALIGNED_MESHES_DIR) if f.lower().endswith('.obj')]
        if not obj_files:
            raise FileNotFoundError(f"AlignedMeshes目录中没有找到OBJ文件")
        
        print("可用的3D模型文件:")
        for i, obj_file in enumerate(obj_files, 1):
            print(f"{i}. {obj_file}")
        
        # 让用户选择一个模型文件
        while True:
            try:
                choice = int(input("请输入要处理的模型文件编号: ")) - 1
                if 0 <= choice < len(obj_files):
                    selected_obj = obj_files[choice]
                    break
                else:
                    print("无效的选择，请重新输入")
            except ValueError:
                print("请输入有效的数字")
        
        # 构建模型文件和对应的JSON文件路径
        mesh_path = os.path.join(ALIGNED_MESHES_DIR, selected_obj)
        base_name = os.path.splitext(selected_obj)[0]
        
        # 查找匹配的JSON文件
        json_path = find_matching_json(base_name, RESULT_DIR)
        if not json_path:
            # 如果找不到匹配的JSON文件，让用户从列表中选择
            json_files = [f for f in os.listdir(RESULT_DIR) if f.lower().endswith('.json')]
            if not json_files:
                raise FileNotFoundError(f"ResultJson目录中没有找到JSON文件")
            
            print("\n未找到自动匹配的JSON文件，请手动选择:")
            for i, json_file in enumerate(json_files, 1):
                print(f"{i}. {json_file}")
            
            while True:
                try:
                    json_choice = int(input("请输入要使用的JSON文件编号: ")) - 1
                    if 0 <= json_choice < len(json_files):
                        json_path = os.path.join(RESULT_DIR, json_files[json_choice])
                        break
                    else:
                        print("无效的选择，请重新输入")
                except ValueError:
                    print("请输入有效的数字")
        
        print(f"\n已选择的文件:")
        print(f"模型文件: {selected_obj}")
        print(f"分割结果: {os.path.basename(json_path)}")
        
        # 显示投影方法菜单
        print("\n===== 投影方法选择 =====")
        print("1. PCA投影 (主成分分析)")
        print("   适用情形: 当需要保持数据的主要特征和分布时，PCA投影能够自动找到数据变化最大的方向，")
        print("   使投影后的图像更好地展示牙齿的整体形态和结构关系。")
        print("2. 法线方向投影")
        print("   适用情形: 当需要沿着颌平面法线方向进行严格的正交投影时，这种方法能够确保投影")
        print("   方向与颌平面垂直，对于需要精确测量或保持特定方向关系的应用更为适合。")
        
        # 让用户选择投影方法
        while True:
            try:
                proj_choice = int(input("请输入投影方法编号 (1/2): "))
                if proj_choice == 1:
                    projection_type = 'pca'
                    break
                elif proj_choice == 2:
                    projection_type = 'normal'
                    break
                else:
                    print("请输入1或2")
            except ValueError:
                print("请输入有效的数字")
        
        # 询问是否需要加深特定牙齿
        while True:
            highlight_input = input("\n是否需要加深特定牙齿？(Y/N): ").strip().upper()
            if highlight_input in ['Y', 'N']:
                highlight_teeth = (highlight_input == 'Y')
                break
            else:
                print("请输入Y或N")
        
        if highlight_teeth:
            print("将加深标签为14-17,24-27的牙齿")
        
        # 设置输出分辨率
        dpi = 600  # 默认分辨率
        
        print("\n===== 开始处理 =====")
        print(f"输出分辨率: {dpi} DPI")
        print(f"投影类型: {projection_type}")
        
        # 加载模型
        mesh = load_mesh(mesh_path)
        
        # 加载分割结果
        labels = load_segmentation_result(json_path)
        
        # 验证顶点和标签数量是否匹配
        if len(labels) != len(mesh.vertices):
            raise ValueError(f"顶点数量与标签数量不匹配: {len(mesh.vertices)}个顶点, {len(labels)}个标签")
        
        # 识别关键点
        p1, p2, p3 = find_tooth_keypoints(mesh, labels, mesh_path)
        
        # 生成平面
        a, b, c, d, normal = calculate_plane_equation(p1, p2, p3)
        
        # 筛选出牙列顶点
        tooth_vertices = filter_tooth_vertices(mesh.vertices, labels)
        
        # 获取牙列顶点的标签
        tooth_labels_indices = labels != 0
        tooth_labels_subset = labels[tooth_labels_indices]
        
        # 投影牙列顶点到平面
        projected_points = project_points_to_plane(tooth_vertices, a, b, c, d, normal)
        
        # 转换为2D坐标
        points_2d = project_to_2d(projected_points, normal, projection_type)
        
        # 生成输出文件名，包含投影类型信息和是否加深牙齿的信息
        base_filename = os.path.splitext(os.path.basename(mesh_path))[0]
        projection_suffix = projection_type
        highlight_suffix = '_highlighted' if highlight_teeth else ''
        output_path = os.path.join(JAWPLANE_DIR, f'{base_filename}_jawplane_{projection_suffix}{highlight_suffix}.png')
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 生成并保存图像
        generate_projection_image(points_2d, output_path, dpi, 
                                labels=tooth_labels_subset, 
                                vertices=tooth_vertices, 
                                highlight_teeth=highlight_teeth)
        
        print("\n===== 处理完成 =====")
        print(f"投影图像已保存至: {output_path}")
        
    except FileNotFoundError as e:
        print(f"错误: 文件未找到 - {str(e)}")
        print("请检查文件路径是否正确")
    except ValueError as e:
        print(f"错误: 数据处理错误 - {str(e)}")
        print("请检查输入文件的格式和内容")
    except ImportError as e:
        print(f"错误: 缺少必要的依赖库 - {str(e)}")
        print("请运行: pip install numpy trimesh scipy matplotlib sklearn")
    except KeyboardInterrupt:
        print("\n操作已取消")
    except Exception as e:
        print(f"错误: 处理过程中发生未知错误 - {str(e)}")
        print("请检查输入文件和系统环境")
        import traceback
        print("详细错误信息:")
        traceback.print_exc()
    finally:
        input("\n按Enter键退出...")


if __name__ == '__main__':
    main()