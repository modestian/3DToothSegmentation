import numpy as np
import trimesh
import os
import json
from scipy.spatial import distance
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
from scipy.spatial import cKDTree
from PIL import Image, ImageFilter, ImageFile

# 设置PIL允许的最大图像像素限制，避免DecompressionBombError
Image.MAX_IMAGE_PIXELS = None  # 允许任意大小的图像
# 设置路径（云服务器路径）

def calculate_gaussian_curvature(mesh, k_neighbors=10):
    """
    计算网格顶点的高斯曲率
    :param mesh: 3D模型对象
    :param k_neighbors: 用于曲率计算的最近邻数量
    :return: 每个顶点的高斯曲率数组
    """
    vertices = mesh.vertices
    n_vertices = len(vertices)
    
    # 构建KD树以快速查找最近邻
    kdtree = cKDTree(vertices)
    
    # 初始化曲率数组
    curvatures = np.zeros(n_vertices)
    
    # 为每个顶点计算曲率
    for i in range(n_vertices):
        # 查找k个最近邻
        distances, indices = kdtree.query(vertices[i], k=k_neighbors+1)
        neighbors = vertices[indices[1:]]  # 排除自身
        
        # 计算邻域中心和协方差矩阵
        mean = np.mean(neighbors, axis=0)
        centered = neighbors - mean
        covariance = centered.T @ centered / (k_neighbors - 1)
        
        # 计算特征值（从协方差矩阵）
        eigenvalues, _ = np.linalg.eigh(covariance)
        eigenvalues = eigenvalues[::-1]  # 从大到小排序
        
        # 计算高斯曲率（特征值的乘积）
        # 注意：这里使用简化的曲率近似计算
        if eigenvalues[0] > 0 and eigenvalues[1] > 0 and eigenvalues[2] > 0:
            curvatures[i] = eigenvalues[0] * eigenvalues[2] / eigenvalues[1]**2
        else:
            curvatures[i] = 0
    
    return curvatures

def determine_tooth_orientation(tooth_vertices, jaw_type, tooth_label):
    """
    确定牙齿的方向（包括牙列方向和舌面方向）
    :param tooth_vertices: 牙齿顶点
    :param jaw_type: 上下颌类型
    :param tooth_label: 牙齿标签
    :return: (牙列方向向量, 舌面方向向量)
    """
    # 计算牙齿的中心和主轴方向（使用PCA）
    pca = PCA(n_components=3)
    pca.fit(tooth_vertices)
    
    # 主成分表示牙齿的主要延伸方向
    main_axis = pca.components_[0]
    
    # 确定牙列方向（对于上下颌可能不同）
    if jaw_type == 'upper':
        # 上颌牙列通常在X-Z平面延伸
        if abs(main_axis[0]) > abs(main_axis[2]):
            dental_arch_dir = np.array([1, 0, 0]) * np.sign(main_axis[0])
        else:
            dental_arch_dir = np.array([0, 0, 1]) * np.sign(main_axis[2])
    else:  # lower
        # 下颌牙列通常在X-Z平面延伸
        if abs(main_axis[0]) > abs(main_axis[2]):
            dental_arch_dir = np.array([1, 0, 0]) * np.sign(main_axis[0])
        else:
            dental_arch_dir = np.array([0, 0, 1]) * np.sign(main_axis[2])
    
    # 确定舌面方向（基于上下颌和牙齿位置）
    # 对于前牙，舌面通常朝向内侧（负值方向）
    # 对于磨牙，舌面方向可能需要更复杂的判断
    if tooth_label in [11, 21]:  # 切牙
        if jaw_type == 'upper':
            # 上颌切牙舌面通常朝向Y轴负方向
            lingual_dir = np.array([0, -1, 0])
        else:
            # 下颌切牙舌面通常朝向Y轴正方向
            lingual_dir = np.array([0, 1, 0])
    elif tooth_label in [16, 26]:  # 磨牙
        # 对于磨牙，舌面方向需要考虑牙齿在牙列中的位置
        # 16是左上磨牙，26是右上磨牙
        if jaw_type == 'upper':
            if tooth_label == 16:  # 左上磨牙
                lingual_dir = np.array([0, -1, 0]) + np.array([-1, 0, 0]) * 0.3
            else:  # 26 右上磨牙
                lingual_dir = np.array([0, -1, 0]) + np.array([1, 0, 0]) * 0.3
        else:
            if tooth_label == 16:  # 左下磨牙
                lingual_dir = np.array([0, 1, 0]) + np.array([-1, 0, 0]) * 0.3
            else:  # 26 右下磨牙
                lingual_dir = np.array([0, 1, 0]) + np.array([1, 0, 0]) * 0.3
    else:  # 其他牙齿
        if jaw_type == 'upper':
            lingual_dir = np.array([0, -1, 0])
        else:
            lingual_dir = np.array([0, 1, 0])
    
    # 归一化方向向量
    dental_arch_dir = dental_arch_dir / np.linalg.norm(dental_arch_dir)
    lingual_dir = lingual_dir / np.linalg.norm(lingual_dir)
    
    return dental_arch_dir, lingual_dir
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
    识别特定牙齿的关键点：
    - 对于11,21（中切牙）：识别最高点
    - 对于16,26（磨牙）：识别舌侧前牙尖（通过高斯曲率和方向确定）
    :param mesh: 3D模型对象
    :param labels: 顶点标签数组
    :param mesh_path: 模型文件路径
    :return: 三个关键点坐标（中切牙中点、左磨牙舌侧前牙尖、右磨牙舌侧前牙尖）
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
    
    print(f"左中切牙最高点坐标: {left_incisor_highest}")
    print(f"右中切牙最高点坐标: {right_incisor_highest}")
    
    # 计算中点1
    mid_point = (left_incisor_highest + right_incisor_highest) / 2
    print(f"中切牙中点坐标: {mid_point}")
    
    # 找到左右第一磨牙
    left_molar_vertices = vertices[labels == current_labels['first_molar_left']]
    right_molar_vertices = vertices[labels == current_labels['first_molar_right']]
    
    if len(left_molar_vertices) == 0 or len(right_molar_vertices) == 0:
        # 输出更详细的错误信息
        print(f"警告: 找不到第一磨牙顶点。当前使用的标签: 左第一磨牙={current_labels['first_molar_left']}, 右第一磨牙={current_labels['first_molar_right']}")
        print(f"请根据上面显示的分割结果中的标签值修改 tooth_labels 字典中的映射")
        raise ValueError("无法找到第一磨牙顶点，请检查分割结果或更新标签映射")
    
    # 计算高斯曲率以识别牙尖
    curvatures = calculate_gaussian_curvature(mesh)
    
    # 获取整个模型中顶点的全局索引
    all_vertices = mesh.vertices
    
    # 找到左磨牙的舌侧前牙尖
    left_molar_indices = np.where(labels == current_labels['first_molar_left'])[0]
    left_molar_curvatures = curvatures[left_molar_indices]
    
    # 确定左磨牙的方向
    left_molar_dental_arch_dir, left_molar_lingual_dir = determine_tooth_orientation(
        left_molar_vertices, jaw_type, 16)  # 16是左上/左下第一磨牙
    
    # 根据高斯曲率找到牙尖候选点（高曲率值的点）
    curvature_threshold = np.percentile(left_molar_curvatures, 90)  # 取前10%的高曲率点
    candidate_indices = left_molar_indices[left_molar_curvatures > curvature_threshold]
    candidate_vertices = all_vertices[candidate_indices]
    
    print(f"左磨牙找到 {len(candidate_vertices)} 个高曲率候选点")
    
    # 从候选点中选择符合舌侧前位置的点
    if len(candidate_vertices) > 0:
        # 计算每个候选点相对于牙齿中心的位置
        left_molar_center = np.mean(left_molar_vertices, axis=0)
        
        # 对于左磨牙，前牙尖应该在牙列前方向且舌侧方向
        best_score = -np.inf
        left_molar_cusp = None
        
        for i, vertex in enumerate(candidate_vertices):
            # 计算向量
            vec_from_center = vertex - left_molar_center
            vec_from_center = vec_from_center / np.linalg.norm(vec_from_center)
            
            # 计算前向得分（面向牙列前方）
            # 对于左磨牙，前方通常是-Z方向或-X方向
            if jaw_type == 'upper':
                forward_dir = np.array([0, 0, -1])  # 假设Z轴指向后方
            else:
                forward_dir = np.array([0, 0, -1])
            
            forward_score = np.dot(vec_from_center, forward_dir)
            
            # 计算舌侧得分
            lingual_score = np.dot(vec_from_center, left_molar_lingual_dir)
            
            # 综合得分（舌侧方向权重更高）
            score = forward_score * 0.4 + lingual_score * 0.6
            
            # 同时优先选择较高的点
            height_score = vertex[1] / np.max(all_vertices[:, 1])  # 归一化高度
            score += height_score * 0.2
            
            if score > best_score:
                best_score = score
                left_molar_cusp = vertex
        
        if left_molar_cusp is None:
            # 如果没有找到合适的点，回退到最高点
            left_molar_highest_idx = np.argmax(left_molar_vertices[:, 1])
            left_molar_cusp = left_molar_vertices[left_molar_highest_idx]
    else:
        # 如果没有高曲率候选点，回退到最高点
        left_molar_highest_idx = np.argmax(left_molar_vertices[:, 1])
        left_molar_cusp = left_molar_vertices[left_molar_highest_idx]
    
    print(f"左磨牙舌侧前牙尖坐标: {left_molar_cusp}")
    
    # 同理找到右磨牙的舌侧前牙尖
    right_molar_indices = np.where(labels == current_labels['first_molar_right'])[0]
    right_molar_curvatures = curvatures[right_molar_indices]
    
    # 确定右磨牙的方向
    right_molar_dental_arch_dir, right_molar_lingual_dir = determine_tooth_orientation(
        right_molar_vertices, jaw_type, 26)  # 26是右上/右下第一磨牙
    
    # 根据高斯曲率找到牙尖候选点
    curvature_threshold = np.percentile(right_molar_curvatures, 90)  # 取前10%的高曲率点
    candidate_indices = right_molar_indices[right_molar_curvatures > curvature_threshold]
    candidate_vertices = all_vertices[candidate_indices]
    
    print(f"右磨牙找到 {len(candidate_vertices)} 个高曲率候选点")
    
    # 从候选点中选择符合舌侧前位置的点
    if len(candidate_vertices) > 0:
        # 计算每个候选点相对于牙齿中心的位置
        right_molar_center = np.mean(right_molar_vertices, axis=0)
        
        # 对于右磨牙，前牙尖应该在牙列前方向且舌侧方向
        best_score = -np.inf
        right_molar_cusp = None
        
        for i, vertex in enumerate(candidate_vertices):
            # 计算向量
            vec_from_center = vertex - right_molar_center
            vec_from_center = vec_from_center / np.linalg.norm(vec_from_center)
            
            # 计算前向得分（面向牙列前方）
            if jaw_type == 'upper':
                forward_dir = np.array([0, 0, -1])  # 假设Z轴指向后方
            else:
                forward_dir = np.array([0, 0, -1])
            
            forward_score = np.dot(vec_from_center, forward_dir)
            
            # 计算舌侧得分
            lingual_score = np.dot(vec_from_center, right_molar_lingual_dir)
            
            # 综合得分（舌侧方向权重更高）
            score = forward_score * 0.4 + lingual_score * 0.6
            
            # 同时优先选择较高的点
            height_score = vertex[1] / np.max(all_vertices[:, 1])  # 归一化高度
            score += height_score * 0.2
            
            if score > best_score:
                best_score = score
                right_molar_cusp = vertex
        
        if right_molar_cusp is None:
            # 如果没有找到合适的点，回退到最高点
            right_molar_highest_idx = np.argmax(right_molar_vertices[:, 1])
            right_molar_cusp = right_molar_vertices[right_molar_highest_idx]
    else:
        # 如果没有高曲率候选点，回退到最高点
        right_molar_highest_idx = np.argmax(right_molar_vertices[:, 1])
        right_molar_cusp = right_molar_vertices[right_molar_highest_idx]
    
    print(f"右磨牙舌侧前牙尖坐标: {right_molar_cusp}")
    
    # 返回三个点：中切牙中点、左磨牙舌侧前牙尖、右磨牙舌侧前牙尖
    return mid_point, left_molar_cusp, right_molar_cusp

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

def apply_sharpening(image_path, dpi):
    """
    对图像应用锐化处理
    
    :param image_path: 图像路径
    :param dpi: 图像分辨率
    """
    try:
        # 打开图像
        img = Image.open(image_path)
        
        # 检查图像大小，对于特别大的图像，先降低分辨率再处理
        width, height = img.size
        total_pixels = width * height
        max_pixels = 178956970  # PIL默认的安全限制
        
        if total_pixels > max_pixels:
            # 计算缩放因子，将图像缩小到安全限制内
            scale_factor = np.sqrt(max_pixels / total_pixels)
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            print(f"图像太大 ({total_pixels} 像素)，正在缩小到安全尺寸: {new_width}x{new_height}")
            
            # 先缩小图像
            img = img.resize((new_width, new_height), Image.LANCZOS)
            
            # 应用锐化处理
            if dpi > 1200:
                img = img.filter(ImageFilter.SHARPEN)
                img = img.filter(ImageFilter.SHARPEN)
            elif dpi > 600:
                img = img.filter(ImageFilter.SHARPEN)
            else:
                kernel = [0, -1, 0, -1, 5, -1, 0, -1, 0]
                img = img.filter(ImageFilter.Kernel((3, 3), kernel, scale=1))
            
            # 保存缩小后的图像
            img.save(image_path)
            print(f"已对缩小后的图像应用锐化处理并保存: {image_path}")
        else:
            # 正常锐化处理流程
            # 根据DPI动态调整锐化强度
            if dpi > 1200:
                # 高分辨率图像使用更强的锐化
                img = img.filter(ImageFilter.SHARPEN)
                img = img.filter(ImageFilter.SHARPEN)  # 应用两次锐化
            elif dpi > 600:
                # 中等分辨率使用标准锐化
                img = img.filter(ImageFilter.SHARPEN)
            else:
                # 低分辨率使用轻微锐化
                # 使用自定义锐化滤镜，强度较弱
                kernel = [0, -1, 0, -1, 5, -1, 0, -1, 0]  # 简单锐化卷积核
                img = img.filter(ImageFilter.Kernel((3, 3), kernel, scale=1))
            
            # 保存处理后的图像
            img.save(image_path)
            print(f"已对图像应用锐化处理: {image_path}")
    except Exception as e:
        print(f"锐化处理过程中出错: {str(e)}")
        # 如果锐化失败，保持原始图像不变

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
    # 根据DPI动态调整图像尺寸
    # 基础尺寸
    base_size = 10
    # 根据DPI比例调整尺寸，但限制最大尺寸以避免内存问题
    dpi_factor = dpi / 600.0
    
    # 根据DPI设置不同的缩放策略
    if dpi > 1200:
        # 对于高分辨率，略微增加尺寸
        scale_factor = 1.1  # 只增加10%
    elif dpi > 600:
        # 对于中等高分辨率，适度增加尺寸
        scale_factor = 1.2  # 增加20%
    else:
        # 低分辨率保持接近原始比例
        scale_factor = 1.0  # 基本不变
    
    figsize = (base_size * scale_factor, base_size * scale_factor)
    print(f"使用的图像尺寸: {figsize}, DPI: {dpi}")
    plt.figure(figsize=figsize, dpi=dpi, facecolor='white')
    
    # 计算合适的bins数量 - 改进版本
    # 增加基础分箱数量，并根据DPI动态调整
    base_bin_count = int(np.sqrt(len(points_2d)) * 1.0)  # 增加比例因子
    # 根据DPI动态调整分箱数量
    dpi_factor = dpi / 600.0  # 相对于600 DPI的比例
    bin_count = int(base_bin_count * dpi_factor)
    bin_count = max(100, min(bin_count, 1000))  # 扩大合理范围
    print(f"使用的直方图分箱数量: {bin_count}")
    
    # 根据DPI选择插值方法
    if dpi > 1200:
        interpolation_method = 'lanczos'  # 最高质量，适合超高清图像
    else:
        interpolation_method = 'bicubic'  # 比bilinear质量更高
    print(f"使用的插值方法: {interpolation_method}")
    
    # 设置对比度增强参数
    contrast_factor = 0.1  # 对比度调整因子，值越小对比度越高
    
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
        
        # 应用对比度增强 - 裁剪直方图的低和高百分位
        H_base_min = np.percentile(H_base, contrast_factor * 100)
        H_base_max = np.percentile(H_base, 100 - contrast_factor * 100)
        
        # 使用反向灰度显示所有牙齿（高密度区域更亮）
        plt.imshow(H_base.T, 
                  origin='lower', 
                  cmap='gray_r', 
                  interpolation=interpolation_method,
                  vmin=H_base_min, vmax=H_base_max,  # 增强对比度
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
                
                # 对高亮区域也应用对比度增强
                H_high_min = np.percentile(H_highlighted, contrast_factor * 100)
                H_high_max = np.percentile(H_highlighted, 100 - contrast_factor * 100)
                
                # 在这些区域上叠加更深的颜色（使用正常灰度使高密度区域更暗）
                # 只在有加深牙齿的区域叠加，避免黑色矩形背景
                plt.imshow(H_highlighted.T, 
                          origin='lower', 
                          cmap='gray',  # 正常灰度（非反向），使高密度区域更暗
                          alpha=0.6,    # 半透明叠加，保持基础图像可见
                          interpolation=interpolation_method,
                          vmin=H_high_min, vmax=H_high_max,  # 增强对比度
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
        
        # 应用对比度增强
        H_min = np.percentile(H, contrast_factor * 100)
        H_max = np.percentile(H, 100 - contrast_factor * 100)
        
        # 使用灰度颜色映射，反向显示（高密度区域更亮）
        plt.imshow(H.T, 
                  origin='lower', 
                  cmap='gray_r',  # 反向灰度图
                  interpolation=interpolation_method,
                  vmin=H_min, vmax=H_max,  # 增强对比度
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
    
    # 应用图像锐化处理
    apply_sharpening(output_path, dpi)
    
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
    print("===== 𬌗平面投影图像生成工具 =====")
    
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
        print("\n===== 分辨率选择 =====")
        print("1. 600 DPI (标准质量)")
        print("2. 1200 DPI (高质量)")
        print("3. 2400 DPI (超高质量)")
        
        while True:
            try:
                dpi_choice = int(input("请输入分辨率选项 (1/2/3): "))
                if dpi_choice == 1:
                    dpi = 600
                    break
                elif dpi_choice == 2:
                    dpi = 1200
                    break
                elif dpi_choice == 3:
                    dpi = 2400
                    break
                else:
                    print("请输入1、2或3")
            except ValueError:
                print("请输入有效的数字")
        
        print("\n===== 开始处理 =====")
        print(f"输出分辨率: {dpi} DPI")
        print(f"投影类型: {projection_type}")
        print("使用新的关键点识别方法: 中切牙中点和磨牙舌侧前牙尖")
        
        # 加载模型
        mesh = load_mesh(mesh_path)
        
        # 加载分割结果
        labels = load_segmentation_result(json_path)
        
        # 验证顶点和标签数量是否匹配
        if len(labels) != len(mesh.vertices):
            raise ValueError(f"顶点数量与标签数量不匹配: {len(mesh.vertices)}个顶点, {len(labels)}个标签")
        
        # 识别关键点：中切牙中点和磨牙舌侧前牙尖
        incisor_midpoint, left_molar_point, right_molar_point = find_tooth_keypoints(mesh, labels, mesh_path)
        
        # 输出识别到的关键点信息
        print(f"识别到的关键点：")
        print(f"中切牙中点: {incisor_midpoint}")
        print(f"左磨牙舌侧前牙尖: {left_molar_point}")
        print(f"右磨牙舌侧前牙尖: {right_molar_point}")
        
        # 使用这三个点确定𬌗平面
        p1, p2, p3 = incisor_midpoint, left_molar_point, right_molar_point
        
        # 生成𬌗平面
        a, b, c, d, normal = calculate_plane_equation(p1, p2, p3)
        print(f"生成的𬌗平面方程: {a:.4f}x + {b:.4f}y + {c:.4f}z + {d:.4f} = 0")
        print(f"平面法线方向: {normal}")
        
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
        output_path = os.path.join(JAWPLANE_DIR, f'{base_filename}_occlusal_plane_{projection_suffix}{highlight_suffix}.png')
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 生成并保存图像
        generate_projection_image(points_2d, output_path, dpi, 
                                labels=tooth_labels_subset, 
                                vertices=tooth_vertices, 
                                highlight_teeth=highlight_teeth)
        
        print("\n===== 处理完成 =====")
        print(f"投影图像已保存至: {output_path}")
        print("使用新的关键点识别方法成功生成了基于中切牙中点和磨牙舌侧前牙尖的𬌗平面")
        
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