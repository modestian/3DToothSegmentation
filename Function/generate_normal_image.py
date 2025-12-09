import numpy as np
import trimesh
import os
import json
from scipy.spatial import distance
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from scipy.spatial import cKDTree
from PIL import Image

# 设置PIL允许的最大图像像素限制
Image.MAX_IMAGE_PIXELS = None

# 设置路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALIGNED_MESHES_DIR = os.path.join(BASE_DIR, 'AlignedMeshes')
RESULT_DIR = os.path.join(BASE_DIR, 'ResultJson')
JAWPLANE_DIR = os.path.join(BASE_DIR, 'JawPlaneOutput')

# 确保输出目录存在
os.makedirs(JAWPLANE_DIR, exist_ok=True)

# ==========================================
# [修复1] 重命名全局字典为常量格式，避免变量名冲突
# ==========================================
TOOTH_LABEL_MAP = {
    'upper': {
        'central_incisor_left': 11,  # 左中切牙
        'central_incisor_right': 21,  # 右中切牙
        'first_molar_left': 16,      # 左第一磨牙
        'first_molar_right': 26      # 右第一磨牙
    },
    'lower': {
        'central_incisor_left': 31,
        'central_incisor_right': 41,
        'first_molar_left': 36,
        'first_molar_right': 46
    }
}

def load_mesh(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    # process=True 会自动计算法线并修复简单的拓扑错误
    mesh = trimesh.load(file_path, process=True)
    print(f"成功加载模型: {file_path}")
    print(f"模型包含 {len(mesh.vertices)} 个顶点和 {len(mesh.faces)} 个面")
    return mesh

def load_segmentation_result(json_path):
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"分割结果文件不存在: {json_path}")

    with open(json_path, 'r') as f:
        data = json.load(f)

    possible_keys = ['vertex_labels', 'labels', 'predictions', 'pred', 'segmentation']

    for key in possible_keys:
        if key in data:
            return np.array(data[key])

    for key, value in data.items():
        if isinstance(value, dict):
            for sub_key in possible_keys:
                if sub_key in value:
                    return np.array(value[sub_key])

    raise ValueError(f"无法在JSON文件中找到有效的分割结果数据")

def determine_jaw_type_from_filename(file_path):
    filename = os.path.splitext(os.path.basename(file_path))[0].lower()
    if 'upper' in filename:
        return 'upper'
    elif 'lower' in filename:
        return 'lower'
    else:
        print("警告：无法从文件名判断上下颌类型，默认使用'upper'")
        return 'upper'

def calculate_gaussian_curvature(mesh, k_neighbors=10):
    vertices = mesh.vertices
    n_vertices = len(vertices)
    kdtree = cKDTree(vertices)
    curvatures = np.zeros(n_vertices)

    # 批量查询可能会更快，但为了保持原逻辑结构，这里不做大改
    # query 返回 (distances, indices)
    _, all_indices = kdtree.query(vertices, k=k_neighbors + 1)
    
    for i in range(n_vertices):
        indices = all_indices[i]
        neighbors = vertices[indices[1:]] # 排除自身
        
        if len(neighbors) < 3: 
            continue

        mean = np.mean(neighbors, axis=0)
        centered = neighbors - mean
        # 计算协方差
        covariance = centered.T @ centered / (len(neighbors) - 1)
        
        try:
            eigenvalues, _ = np.linalg.eigh(covariance)
            eigenvalues = eigenvalues[::-1] # 降序
            
            if eigenvalues[0] > 0 and eigenvalues[1] > 0 and eigenvalues[2] > 0:
                # 简化的高斯曲率近似
                curvatures[i] = eigenvalues[0] * eigenvalues[2] / (eigenvalues[1] ** 2)
        except np.linalg.LinAlgError:
            pass

    return curvatures

def determine_tooth_orientation(tooth_vertices, jaw_type, tooth_label):
    if len(tooth_vertices) < 3:
        return np.array([0,0,1]), np.array([0,-1,0])

    pca = PCA(n_components=3)
    pca.fit(tooth_vertices)
    main_axis = pca.components_[0]

    # 确定牙列方向
    if abs(main_axis[0]) > abs(main_axis[2]):
        dental_arch_dir = np.array([1, 0, 0]) * np.sign(main_axis[0])
    else:
        dental_arch_dir = np.array([0, 0, 1]) * np.sign(main_axis[2])

    # 确定舌面方向
    if tooth_label in [11, 21, 31, 41]: # 切牙
        lingual_dir = np.array([0, -1, 0]) if jaw_type == 'upper' else np.array([0, 1, 0])
    elif tooth_label in [16, 26, 36, 46]: # 磨牙
        base_dir = np.array([0, -1, 0]) if jaw_type == 'upper' else np.array([0, 1, 0])
        side_offset = np.array([-1, 0, 0]) if (tooth_label in [16, 36]) else np.array([1, 0, 0])
        lingual_dir = base_dir + side_offset * 0.3
    else:
        lingual_dir = np.array([0, -1, 0]) if jaw_type == 'upper' else np.array([0, 1, 0])

    dental_arch_dir = dental_arch_dir / (np.linalg.norm(dental_arch_dir) + 1e-6)
    lingual_dir = lingual_dir / (np.linalg.norm(lingual_dir) + 1e-6)

    return dental_arch_dir, lingual_dir

def find_tooth_keypoints(mesh, labels, mesh_path):
    vertices = mesh.vertices
    jaw_type = determine_jaw_type_from_filename(mesh_path)
    print(f"从文件名判断为{jaw_type}颌模型")

    # ==========================================
    # [修复2] 使用重命名后的全局字典 TOOTH_LABEL_MAP
    # ==========================================
    current_labels = TOOTH_LABEL_MAP[jaw_type]
    
    # 1. 找中切牙
    l_incisor_idx = np.where(labels == current_labels['central_incisor_left'])[0]
    r_incisor_idx = np.where(labels == current_labels['central_incisor_right'])[0]

    if len(l_incisor_idx) == 0 or len(r_incisor_idx) == 0:
        raise ValueError("无法找到中切牙顶点，请检查分割结果")

    l_incisor_v = vertices[l_incisor_idx]
    r_incisor_v = vertices[r_incisor_idx]

    # 最高点 (Y轴最大)
    l_top = l_incisor_v[np.argmax(l_incisor_v[:, 1])]
    r_top = r_incisor_v[np.argmax(r_incisor_v[:, 1])]
    
    mid_point = (l_top + r_top) / 2
    print(f"中切牙中点坐标: {mid_point}")

    # 2. 找磨牙
    l_molar_idx = np.where(labels == current_labels['first_molar_left'])[0]
    r_molar_idx = np.where(labels == current_labels['first_molar_right'])[0]

    if len(l_molar_idx) == 0 or len(r_molar_idx) == 0:
        raise ValueError("无法找到第一磨牙顶点")

    # 计算曲率
    curvatures = calculate_gaussian_curvature(mesh)
    
    # 定义辅助函数找牙尖
    def find_cusp(indices, tooth_id, label_name):
        tooth_v = vertices[indices]
        tooth_curv = curvatures[indices]
        
        _, lingual_dir = determine_tooth_orientation(tooth_v, jaw_type, tooth_id)
        
        # 筛选高曲率点
        if len(tooth_curv) > 0:
            thresh = np.percentile(tooth_curv, 90)
            candidate_mask = tooth_curv > thresh
            cand_indices = indices[candidate_mask]
            cand_v = vertices[cand_indices]
        else:
            cand_v = np.array([])

        best_cusp = None
        
        if len(cand_v) > 0:
            center = np.mean(tooth_v, axis=0)
            best_score = -np.inf
            
            forward_dir = np.array([0, 0, -1]) # 假设Z轴向后

            for v in cand_v:
                vec = v - center
                vec = vec / (np.linalg.norm(vec) + 1e-6)
                
                # 评分: 偏前 + 偏舌侧 + 偏高
                f_score = np.dot(vec, forward_dir)
                l_score = np.dot(vec, lingual_dir)
                h_score = v[1] / (np.max(vertices[:, 1]) + 1e-6)
                
                score = f_score * 0.4 + l_score * 0.6 + h_score * 0.2
                
                if score > best_score:
                    best_score = score
                    best_cusp = v
        
        # 回退策略：如果找不到特征点，用最高点
        if best_cusp is None:
            print(f"未找到{label_name}显著牙尖，使用最高点代替")
            best_cusp = tooth_v[np.argmax(tooth_v[:, 1])]
            
        return best_cusp

    left_cusp = find_cusp(l_molar_idx, current_labels['first_molar_left'], "左磨牙")
    right_cusp = find_cusp(r_molar_idx, current_labels['first_molar_right'], "右磨牙")

    print(f"左磨牙关键点: {left_cusp}")
    print(f"右磨牙关键点: {right_cusp}")

    return mid_point, left_cusp, right_cusp

def calculate_plane_equation(p1, p2, p3):
    v1 = p2 - p1
    v2 = p3 - p1
    normal = np.cross(v1, v2)
    normal = normal / (np.linalg.norm(normal) + 1e-6)
    
    a, b, c = normal
    d = -np.dot(normal, p1)
    
    print(f"平面法向量: {normal}")
    return a, b, c, d, normal

def project_points_to_plane(points, a, b, c, d, normal):
    # 点到平面距离公式 (有向距离)
    distances = (np.dot(points, normal) + d) 
    # 投影点 = 原点 - 距离 * 法向量
    projected_points = points - np.outer(distances, normal)
    return projected_points

def project_to_2d(projected_points, normal, projection_type='pca'):
    centered = projected_points - np.mean(projected_points, axis=0)
    
    if projection_type == 'pca':
        pca = PCA(n_components=2)
        pca.fit(centered)
        points_2d = pca.transform(centered)
    else:
        # 简单的正交投影
        basis1 = np.cross(normal, np.array([0, 1, 0]))
        if np.linalg.norm(basis1) < 1e-3:
            basis1 = np.cross(normal, np.array([1, 0, 0]))
        basis1 = basis1 / np.linalg.norm(basis1)
        basis2 = np.cross(normal, basis1)
        
        points_2d = np.column_stack([
            np.dot(centered, basis1),
            np.dot(centered, basis2)
        ])
        
    return points_2d

def generate_normal_image(points_2d, normals, output_path, dpi=600):
    figsize = (10, 10)
    plt.figure(figsize=figsize, dpi=dpi, facecolor='white')

    # 动态计算 bin 数量
    bin_count = min(1000, max(200, int(np.sqrt(len(points_2d)) * 2)))
    
    # 1. 计算密度
    H_density, xedges, yedges = np.histogram2d(
        points_2d[:, 0], points_2d[:, 1], bins=bin_count, density=True
    )
    H_density[H_density == 0] = 1e-10 # 避免除0

    # 2. 分别计算 RGB 通道的加权直方图
    # 法线范围 [-1, 1] -> 映射到 [0, 1]
    norm_colors = (normals + 1.0) / 2.0
    
    def get_weighted_hist(weights):
        H, _, _ = np.histogram2d(
            points_2d[:, 0], points_2d[:, 1], 
            bins=[xedges, yedges], # 使用相同的边界
            weights=weights, density=True
        )
        return H

    H_r = get_weighted_hist(norm_colors[:, 0]) / H_density
    H_g = get_weighted_hist(norm_colors[:, 1]) / H_density
    H_b = get_weighted_hist(norm_colors[:, 2]) / H_density

    # 3. 合并并Clip
    H_rgb = np.dstack((H_r, H_g, H_b))
    H_rgb = np.clip(H_rgb, 0, 1)

    # 4. 绘图 (注意 origin='lower' 和转置)
    # histogram2d 返回的矩阵 H[i, j] 对应 xedges[i] 和 yedges[j]
    # imshow 期望 rows 是 y, cols 是 x，所以通常需要转置
    plt.imshow(H_rgb.transpose(1, 0, 2),
               origin='lower',
               interpolation='bicubic',
               extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]])

    plt.axis('off')
    # 调整比例
    plt.gca().set_aspect('equal', adjustable='box')
    
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=dpi)
    plt.close()
    print(f"已保存法线图: {output_path}")

def find_matching_json(base_name, json_folder):
    import re
    # 精确匹配
    json_path = os.path.join(json_folder, base_name + '.json')
    if os.path.exists(json_path):
        return json_path
        
    # 模糊匹配
    base_clean = re.sub(r'[^a-zA-Z0-9]', '', base_name).lower()
    for f in os.listdir(json_folder):
        if f.endswith('.json'):
            f_clean = re.sub(r'[^a-zA-Z0-9]', '', os.path.splitext(f)[0]).lower()
            if base_clean == f_clean:
                return os.path.join(json_folder, f)
    return None

def main():
    print("===== 法线图生成工具 (Fixed) =====")
    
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
                    print(f"请输入1-{len(obj_files)}之间的有效编号")
            except ValueError:
                print("请输入有效的数字")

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

        print(f"处理: {selected_obj}")
        print(f"JSON: {json_path}")

        # 加载数据
        mesh = load_mesh(mesh_path)
        labels = load_segmentation_result(json_path)

        # 检查数据长度一致性
        if len(mesh.vertices) != len(labels):
            print(f"警告: 顶点数({len(mesh.vertices)})与标签数({len(labels)})不一致!")
            # 简单的截断或报错，视具体情况而定
            min_len = min(len(mesh.vertices), len(labels))
            labels = labels[:min_len]

        # ==========================================
        # [修复3] 修正法线获取逻辑，移除错误的 import
        # ==========================================
        # trimesh load时如果设置了process=True，通常会有vertex_normals
        if mesh.vertex_normals is None or len(mesh.vertex_normals) == 0:
            print("正在计算顶点法线...")
            mesh.fix_normals() # 确保面法线正确
            # 这种方式在Trimesh中通常是自动的，如果没有，手动调用
            # 也可以使用: trimesh.geometry.weighted_vertex_normals(len(mesh.vertices), mesh.faces, mesh.face_normals)
        
        all_normals = mesh.vertex_normals

        # ==========================================
        # [修复4] 变量名修改，防止覆盖全局 TOOTH_LABEL_MAP
        # ==========================================
        # 原代码：tooth_labels = labels[labels != 0] -> 导致全局字典被覆盖
        # 修改为：
        valid_mask = labels != 0
        active_tooth_vertices = mesh.vertices[valid_mask]
        active_tooth_normals = all_normals[valid_mask]
        # 这里实际上不需要提取 active_tooth_labels，除非后面要用

        # 识别关键点 (传入完整mesh和labels)
        mid_point, l_cusp, r_cusp = find_tooth_keypoints(mesh, labels, mesh_path)

        # 建立平面
        a, b, c, d, normal = calculate_plane_equation(mid_point, l_cusp, r_cusp)

        # 投影
        proj_points = project_points_to_plane(active_tooth_vertices, a, b, c, d, normal)
        points_2d = project_to_2d(proj_points, normal)

        # 生成图像
        output_filename = f"{base_name}_normal.png"
        output_path = os.path.join(JAWPLANE_DIR, output_filename)
        
        generate_normal_image(points_2d, active_tooth_normals, output_path)

    except Exception as e:
        print(f"\n发生错误: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()