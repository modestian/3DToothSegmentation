import numpy as np
import trimesh
import os
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
from scipy.spatial import distance
from PIL import Image

# 设置PIL允许的最大图像像素限制
Image.MAX_IMAGE_PIXELS = None

# 设置路径
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ALIGNED_MESHES_DIR = os.path.join(BASE_DIR, 'AlignedMeshes')
JAWPLANE_DIR = os.path.join(BASE_DIR, 'JawPlaneOutput')
RESULT_DIR = os.path.join(BASE_DIR, 'ResultJson')

# 确保输出目录存在
os.makedirs(JAWPLANE_DIR, exist_ok=True)

# 牙齿标签映射
tooth_labels = {
    'upper': {
        'central_incisor_left': 11,
        'central_incisor_right': 21,
        'first_molar_left': 16,
        'first_molar_right': 26
    },
    'lower': {
        'central_incisor_left': 31,
        'central_incisor_right': 41,
        'first_molar_left': 36,
        'first_molar_right': 46
    }
}

def load_segmentation_result(json_path):
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"分割结果文件不存在: {json_path}")
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    labels = np.array(data['labels']).reshape(-1)
    print(f"成功加载分割结果: {json_path}")
    return labels

def determine_jaw_type_from_filename(filename):
    filename_lower = filename.lower()
    if 'upper' in filename_lower or 'maxilla' in filename_lower or 'top' in filename_lower:
        return 'upper'
    elif 'lower' in filename_lower or 'mandible' in filename_lower or 'bottom' in filename_lower:
        return 'lower'
    else:
        return 'upper'

def load_mesh(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    # 加载OBJ模型，保留所有拓扑信息
    mesh = trimesh.load(file_path, process=False, maintain_order=True)
    print(f"成功加载OBJ模型: {file_path}")
    
    # 确保模型有顶点法线
    if not hasattr(mesh, 'vertex_normals') or mesh.vertex_normals is None or len(mesh.vertex_normals) == 0:
        mesh.compute_vertex_normals()
    # 确保模型有面法线
    if not hasattr(mesh, 'face_normals') or mesh.face_normals is None:
        mesh.compute_face_normals()
        
    return mesh

def find_tooth_keypoints(mesh, labels, mesh_path):
    """
    寻找构建坐标系的关键点
    """
    vertices = mesh.vertices
    jaw_type = determine_jaw_type_from_filename(mesh_path)
    current_labels = tooth_labels[jaw_type]

    # 找到左右中切牙
    l_incisor_idx = np.where(labels == current_labels['central_incisor_left'])[0]
    r_incisor_idx = np.where(labels == current_labels['central_incisor_right'])[0]

    if len(l_incisor_idx) == 0 or len(r_incisor_idx) == 0:
        raise ValueError("无法找到中切牙顶点，请检查分割结果")

    l_incisor_v = vertices[l_incisor_idx]
    r_incisor_v = vertices[r_incisor_idx]

    # 中切牙最高点
    l_top = l_incisor_v[np.argmax(l_incisor_v[:, 1])]
    r_top = r_incisor_v[np.argmax(r_incisor_v[:, 1])]
    mid_point = (l_top + r_top) / 2

    # 找到左右第一磨牙
    l_molar_idx = np.where(labels == current_labels['first_molar_left'])[0]
    r_molar_idx = np.where(labels == current_labels['first_molar_right'])[0]

    if len(l_molar_idx) == 0 or len(r_molar_idx) == 0:
        raise ValueError("无法找到第一磨牙顶点")

    # 磨牙最高点
    l_molar_point = vertices[l_molar_idx[np.argmax(vertices[l_molar_idx][:, 1])]]
    r_molar_point = vertices[r_molar_idx[np.argmax(vertices[r_molar_idx][:, 1])]]

    return mid_point, l_molar_point, r_molar_point

def calculate_plane_equation(p1, p2, p3):
    v1 = p2 - p1
    v2 = p3 - p1
    normal = np.cross(v1, v2)
    normal = normal / np.linalg.norm(normal)
    a, b, c = normal
    d = -np.dot(normal, p1)
    return a, b, c, d, normal

def find_matching_json(base_name, json_folder):
    # 尝试直接匹配
    for file in os.listdir(json_folder):
        if file.endswith('.json'):
            if base_name.lower() in file.lower():
                return os.path.join(json_folder, file)
    # 尝试模糊匹配
    import re
    base_name_clean = re.sub(r'[^a-zA-Z0-9]', '', base_name).lower()
    for file in os.listdir(json_folder):
        if file.endswith('.json'):
            file_clean = re.sub(r'[^a-zA-Z0-9]', '', file).lower()
            if base_name_clean in file_clean:
                return os.path.join(json_folder, file)
    return None

def project_mesh_anatomical(mesh, plane_params, keypoints, labels=None, project_only_teeth=False):
    """
    [核心优化] 基于解剖学标志点的投影算法
    1. 建立稳定的局部坐标系 (不再使用PCA)
    2. 执行背面剔除 (Back-face Culling)
    3. 执行深度排序 (Z-sorting)
    """
    a, b, c, d, normal = plane_params
    incisor, l_molar, r_molar = keypoints
    
    vertices = mesh.vertices
    faces = mesh.faces
    face_normals = mesh.face_normals
    
    # 根据选择过滤只包含牙列的面
    if project_only_teeth and labels is not None:
        # 牙列顶点标记 (非零标签)
        tooth_vertices_mask = labels != 0
        
        # 找到所有至少包含一个牙列顶点的面
        # 检查面的每个顶点是否属于牙列
        faces_mask = np.any(tooth_vertices_mask[faces], axis=1)
        
        # 过滤面
        faces = faces[faces_mask]
        face_normals = face_normals[faces_mask]
        
        print(f"牙列过滤: 原始面数 {len(mesh.faces)} -> 牙列面数 {len(faces)}")
    
    # --- 1. 构建解剖学局部坐标系 ---
    # 原点：切牙中点
    origin = incisor
    
    # Z轴：𬌗平面法线
    z_axis = normal
    
    # Y轴初步：从切牙指向双侧磨牙中点的方向（即前后方向）
    molar_midpoint = (l_molar + r_molar) / 2
    y_axis_rough = molar_midpoint - incisor
    y_axis_rough = y_axis_rough / np.linalg.norm(y_axis_rough)
    
    # X轴：Z轴 叉乘 Y轴 (右手法则)
    x_axis = np.cross(y_axis_rough, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    
    # 修正Y轴：确保由Z和X正交生成
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)
    
    print("构建解剖学坐标系完成")
    
    # --- 2. 将所有顶点转换到局部坐标系 ---
    # V_local = (V_world - Origin) dot Basis
    vec_from_origin = vertices - origin
    
    # 计算新的坐标
    x_coords = np.dot(vec_from_origin, x_axis)
    y_coords = np.dot(vec_from_origin, y_axis)
    z_coords = np.dot(vec_from_origin, z_axis) # 这里z_coords实际上就是深度
    
    projected_points_2d = np.column_stack((x_coords, y_coords))
    
    # --- 3. 背面剔除 (Back-face Culling) ---
    # 只有法线方向与投影平面法线夹角小于90度的面才可见
    # 即 dot(face_normal, plane_normal) > 0
    # 注意：取决于法线方向定义，如果是指向外部，我们看的是迎面，点积应为正(或负，视坐标系而定)
    # 这里假设我们看的是模型的"上面"，法线也指向上，所以点积应接近1
    
    # 为了稳健，我们保留 dot > -0.2 的面 (允许稍微一点侧面，防止边缘破损)
    face_dots = np.dot(face_normals, normal)
    visible_mask = face_dots > -0.1 
    
    visible_faces = faces[visible_mask]
    visible_face_dots = face_dots[visible_mask] # 用于计算颜色
    
    print(f"背面剔除: 原始面数 {len(faces)} -> 可见面数 {len(visible_faces)}")
    
    # --- 4. 深度排序 (Painter's Algorithm) ---
    # 计算每个可见面的中心点深度
    # 面中心 = 三个顶点的平均值
    v0 = z_coords[visible_faces[:, 0]]
    v1 = z_coords[visible_faces[:, 1]]
    v2 = z_coords[visible_faces[:, 2]]
    face_depths = (v0 + v1 + v2) / 3.0
    
    # argsort是从小到大，我们通常先画远的(Z值小的/负的)再画近的，或者反之
    # 假设Z轴指向上方，看到的牙齿表面Z值较高。我们应该从低画到高。
    # 根据坐标系构建，Z轴是平面法线。投影是俯视。
    # 应该先画底下的(Depth小)，再画上面的(Depth大)
    sort_indices = np.argsort(face_depths)
    
    sorted_faces = visible_faces[sort_indices]
    sorted_dots = visible_face_dots[sort_indices]
    
    return {
        'points_2d': projected_points_2d,
        'faces': sorted_faces,         # 已排序的面
        'face_dots': sorted_dots,      # 对应的法线夹角值(用于颜色)
        'depths': face_depths[sort_indices],
        'z_coords': z_coords           # 用于生成深度图
    }

def generate_texture_projection(projection_result, output_path, dpi=600):
    """
    绘制排序后的面片
    """
    points_2d = projection_result['points_2d']
    faces = projection_result['faces']
    face_dots = projection_result['face_dots']
    
    # 设置图像尺寸
    figsize = (10, 10)
    plt.figure(figsize=figsize, dpi=dpi, facecolor='white')
    
    # 颜色映射: 根据法线夹角生成明暗 (简单的光照模拟)
    # dot范围理论[-1, 1], 可见部分是[-0.1, 1]. 归一化到颜色
    colors = face_dots
    # 稍微调整对比度
    colors = np.clip(colors, 0, 1)
    
    patches = []
    
    # 构建多边形列表
    # 由于已经排序，matplotlib add_collection 会保持顺序吗？
    # PatchCollection 自身不保证绘制顺序与添加顺序一致，除非 match_original=True 或者手动一个个画
    # 为了效率使用 Collection，但为了正确性需要验证。
    # Matplotlib Collection 通常按列表顺序绘制。
    
    for face in faces:
        face_points = points_2d[face]
        polygon = Polygon(face_points, closed=True)
        patches.append(polygon)
    
    # 创建集合
    p = PatchCollection(patches, cmap='gray', alpha=1.0, linewidths=0.0) # alpha=1.0 不透明，防止混乱
    p.set_array(colors) # 设置颜色值
    p.set_clim(0.2, 1.0) # 设置颜色范围，避免太黑
    
    ax = plt.gca()
    ax.add_collection(p)
    
    # 自动缩放坐标轴
    x_data = points_2d[faces.flatten(), 0]
    y_data = points_2d[faces.flatten(), 1]
    
    # 增加一点边距
    margin = 5
    plt.xlim(x_data.min() - margin, x_data.max() + margin)
    plt.ylim(y_data.min() - margin, y_data.max() + margin)
    
    plt.gca().set_aspect('equal')
    plt.axis('off')
    
    # 保存
    plt.tight_layout(pad=0)
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=dpi)
    plt.close()
    
    print(f"纹理投影图像已保存至: {output_path}")

def generate_depth_map_optimized(projection_result, output_path, dpi=600):
    """
    生成深度图 (使用插值法或者散点图，比直方图更平滑)
    """
    points_2d = projection_result['points_2d']
    z_coords = projection_result['z_coords'] # 原始所有点的深度
    
    # 仅使用可见面的顶点来绘制深度图，避免干扰
    visible_faces = projection_result['faces']
    visible_indices = np.unique(visible_faces.flatten())
    
    valid_x = points_2d[visible_indices, 0]
    valid_y = points_2d[visible_indices, 1]
    valid_z = z_coords[visible_indices]
    
    plt.figure(figsize=(10, 10), dpi=dpi, facecolor='black') # 背景黑
    
    # 使用三角剖分插值绘制平滑深度图
    plt.tricontourf(valid_x, valid_y, valid_z, levels=256, cmap='gray')
    
    plt.gca().set_aspect('equal')
    plt.axis('off')
    
    plt.tight_layout(pad=0)
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=dpi)
    plt.close()
    
    print(f"深度图已保存至: {output_path}")

def main():
    print("===== OBJ模型解剖学投影工具 (优化版) =====")
    
    try:
        # 1. 资源检查
        if not os.path.exists(ALIGNED_MESHES_DIR):
            raise FileNotFoundError(f"目录不存在: {ALIGNED_MESHES_DIR}")

        obj_files = [f for f in os.listdir(ALIGNED_MESHES_DIR) if f.lower().endswith('.obj')]
        if not obj_files:
            raise FileNotFoundError("未找到OBJ文件")

        # 2. 文件选择 (保持原逻辑)
        print("可用的3D模型文件:")
        for i, obj_file in enumerate(obj_files, 1):
            print(f"{i}. {obj_file}")

        while True:
            try:
                choice = int(input("请输入要处理的模型文件编号: ")) - 1
                if 0 <= choice < len(obj_files):
                    selected_obj = obj_files[choice]
                    break
                else:
                    print("无效选择")
            except ValueError:
                print("请输入数字")

        # 3. JSON匹配 (保持原逻辑)
        base_name = os.path.splitext(selected_obj)[0]
        json_path = find_matching_json(base_name, RESULT_DIR)
        
        if not json_path:
            json_files = [f for f in os.listdir(RESULT_DIR) if f.lower().endswith('.json')]
            if not json_files:
                raise FileNotFoundError("ResultJson为空")

            print("\n未找到自动匹配的JSON，请手动选择:")
            for i, f in enumerate(json_files, 1):
                print(f"{i}. {f}")

            while True:
                try:
                    c = int(input("请输入JSON编号: ")) - 1
                    if 0 <= c < len(json_files):
                        json_path = os.path.join(RESULT_DIR, json_files[c])
                        break
                    else:
                        print("无效选择")
                except ValueError:
                    print("输入数字")

        print(f"\n正在处理: {selected_obj}")
        print(f"对应标签: {os.path.basename(json_path)}")

        # 4. 数据加载
        mesh_path = os.path.join(ALIGNED_MESHES_DIR, selected_obj)
        mesh = load_mesh(mesh_path)
        labels = load_segmentation_result(json_path)

        if len(labels) != len(mesh.vertices):
            # 简单的截断处理防止崩溃
            print(f"警告: 顶点数({len(mesh.vertices)}) != 标签数({len(labels)})")
            min_len = min(len(mesh.vertices), len(labels))
            labels = labels[:min_len]

        # 5. 计算关键点
        keypoints = find_tooth_keypoints(mesh, labels, mesh_path)
        p1, p2, p3 = keypoints

        # 6. 计算平面
        a, b, c, d, normal = calculate_plane_equation(p1, p2, p3)
        plane_params = (a, b, c, d, normal)
        print(f"𬌗平面法线: {normal}")

        # 7. 用户选择投影范围
        print("\n投影范围选择:")
        print("1. 只投影牙列")
        print("2. 投影所有内容")
        while True:
            try:
                projection_choice = int(input("请输入选择: "))
                if projection_choice in [1, 2]:
                    project_only_teeth = (projection_choice == 1)
                    break
                else:
                    print("无效选择，请输入1或2")
            except ValueError:
                print("请输入数字")
        
        # 8. 执行优化后的投影 (解剖坐标系 + 排序 + 剔除)
        print("\n执行优化投影计算...")
        projection_result = project_mesh_anatomical(mesh, plane_params, keypoints, labels, project_only_teeth)

        # 8. 生成图像
        texture_output = os.path.join(JAWPLANE_DIR, f"{base_name}_texture_projection.png")
        generate_texture_projection(projection_result, texture_output, dpi=600)

        depth_output = os.path.join(JAWPLANE_DIR, f"{base_name}_depth_map.png")
        generate_depth_map_optimized(projection_result, depth_output, dpi=600)

        print("\n===== 全部完成 =====")

    except Exception as e:
        print(f"\n错误: {str(e)}")
        import traceback
        traceback.print_exc()
        input("按回车退出...")

if __name__ == '__main__':
    main()