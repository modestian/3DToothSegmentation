import sys
import os
import glob
import tempfile
import numpy as np
import subprocess
import time

# ==========================================
# UI & Style Helpers (美化组件)
# ==========================================
class Style:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def print_banner():
    print(f"{Style.HEADER}{Style.BOLD}")
    print("=" * 60)
    print("      TOOTH SEGMENTATION PIPELINE (TGN) - AUTO RUNNER      ")
    print("=" * 60)
    print(f"{Style.ENDC}")

def log_section(title):
    print(f"\n{Style.BOLD}{Style.CYAN}>> {title}{Style.ENDC}")
    print("-" * 60)

def log_step(msg):
    print(f"{Style.BLUE}ℹ {msg}{Style.ENDC}")

def log_success(msg):
    print(f"{Style.GREEN}✔ {msg}{Style.ENDC}")

def log_warning(msg):
    print(f"{Style.WARNING}⚠ {msg}{Style.ENDC}")

def log_error(msg):
    print(f"{Style.FAIL}✖ {msg}{Style.ENDC}")

def log_item(key, value):
    print(f"  ▪ {key:<20}: {Style.BOLD}{value}{Style.ENDC}")

# ==========================================
# Core Functions (核心逻辑 - 保持不变)
# ==========================================

def setup_paths():
    log_section("环境路径配置")
    
    possible_roots = [
        '/root/autodl-tmp/zac/ToothSeg',
        os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    ]
    
    found_root = None
    tooth_group_network_path = None
    
    for root in possible_roots:
        tgn_path = os.path.join(root, 'ToothGroupNetwork-main')
        if os.path.exists(tgn_path):
            found_root = root
            tooth_group_network_path = tgn_path
            log_success(f"找到项目根路径: {found_root}")
            break
    
    if not found_root:
        log_error("找不到 ToothGroupNetwork-main 目录")
        # 简化的调试输出
        log_step(f"当前工作目录: {os.getcwd()}")
        return None
    
    # 添加系统路径
    if tooth_group_network_path not in sys.path:
        sys.path.insert(0, tooth_group_network_path)
    
    external_libs_path = os.path.join(tooth_group_network_path, 'external_libs')
    if os.path.exists(external_libs_path) and external_libs_path not in sys.path:
        sys.path.insert(1, external_libs_path)
    
    # 检查 pointops
    pointops_path = os.path.join(external_libs_path, 'pointops')
    if os.path.exists(pointops_path):
        log_success("External Libs (pointops) 已就绪")
    else:
        log_warning(f"找不到 pointops 目录: {pointops_path}")
    
    return found_root

def check_dependencies():
    log_section("依赖检查")
    missing_deps = []
    pointops_warning = False
    
    deps_to_check = [
        ('torch', 'PyTorch'),
        ('sklearn', 'scikit-learn'),
        ('numpy', 'NumPy'),
        ('open3d', 'Open3D'),
        ('trimesh', 'trimesh')
    ]
    
    all_pass = True
    for imp_name, display_name in deps_to_check:
        try:
            __import__(imp_name)
            print(f"  [{Style.GREEN}OK{Style.ENDC}] {display_name:<15}")
        except ImportError:
            print(f"  [{Style.FAIL}NO{Style.ENDC}] {display_name:<15}")
            missing_deps.append((imp_name, display_name))
            all_pass = False
    
    try:
        __import__('pointops_cuda')
        print(f"  [{Style.GREEN}OK{Style.ENDC}] pointops_cuda")
    except ImportError:
        print(f"  [{Style.WARNING}??{Style.ENDC}] pointops_cuda (可能需要编译)")
        pointops_warning = True
    
    if missing_deps:
        log_error("缺少关键依赖，请先安装。")
        return False
    
    if pointops_warning:
        log_warning("注意：pointops_cuda 未编译，可能影响特定模型推理，但在纯CPU/部分模式下可能可用。")
    
    return True

def preprocess_model_file(input_file, output_dir):
    import trimesh
    import shutil
    
    file_ext = os.path.splitext(input_file)[1].lower()
    file_name = os.path.basename(input_file)
    base_name = os.path.splitext(file_name)[0]
    output_file_path = os.path.join(output_dir, f"{base_name}.obj")
    
    jaw_info = None
    file_lower = base_name.lower()
    if 'upper' in file_lower: jaw_info = 'upper'
    elif 'lower' in file_lower: jaw_info = 'lower'
    
    # 辅助函数：添加 jaw 注释
    def add_jaw_comment(fpath, j_info):
        if not j_info: return
        try:
            with open(fpath, 'r') as f: lines = f.readlines()
            if lines and lines[0].strip().startswith('#'):
                lines.insert(1, f"# {j_info}\n")
            else:
                lines.insert(0, f"# {j_info}\n")
            with open(fpath, 'w') as f: f.writelines(lines)
        except Exception:
            pass

    # 如果已经是 OBJ
    if file_ext == '.obj':
        has_jaw_comment = False
        try:
            with open(input_file, 'r') as f:
                first_line = f.readline().strip()
                if first_line.startswith('#') and ('upper' in first_line.lower() or 'lower' in first_line.lower()):
                    has_jaw_comment = True
                    if 'upper' in first_line.lower(): jaw_info = 'upper'
                    elif 'lower' in first_line.lower(): jaw_info = 'lower'
        except Exception: pass
        
        if not has_jaw_comment and jaw_info:
            try:
                shutil.copy2(input_file, output_file_path)
                add_jaw_comment(output_file_path, jaw_info)
                return output_file_path, True
            except Exception:
                pass # Fallback to simple copy
        
        try:
            shutil.copy2(input_file, output_file_path)
            return output_file_path, True
        except Exception:
            return input_file, False
    
    # 转换非 OBJ 文件
    os.makedirs(output_dir, exist_ok=True)
    try:
        mesh = trimesh.load(input_file)
        if hasattr(mesh, 'vertices'):
            colors = np.ones((len(mesh.vertices), 3)) * 0.50196078
            mesh.visual.vertex_colors = colors
        
        mesh.export(output_file_path)
        if jaw_info:
            add_jaw_comment(output_file_path, jaw_info)
        
        return output_file_path, True
        
    except Exception as e:
        log_error(f"文件转换失败 {file_name}: {e}")
        return input_file, False

def main():
    print_banner()
    
    if not check_dependencies(): return
    
    project_root = setup_paths()
    if not project_root: return
    
    # 导入业务模块
    log_section("模块加载")
    try:
        from inference_pipelines.inference_pipeline_maker import make_inference_pipeline
        from predict_utils import ScanSegmentation
        log_success("推理模块导入成功")
    except ImportError as e:
        log_error(f"模块导入失败: {e}")
        return

    # 路径配置
    data_dir = os.path.join(project_root, 'Input')
    model_dir = os.path.join(project_root, '3dteethseg', 'ckpts(new)')
    save_dir = os.path.join(project_root, 'ResultJson')
    converted_obj_dir = os.path.join(project_root, 'ConvertedOBJ')
    denoised_obj_dir = os.path.join(project_root, 'DenoisedOBJ')
    aligned_meshes_dir = os.path.join(project_root, 'AlignedMeshes')
    align_script_path = os.path.join(project_root, 'Function', 'rotate_direction.py')
    denoise_script_path = os.path.join(project_root, 'Function', 'headless_denoise.py')

    for d in [converted_obj_dir, denoised_obj_dir, aligned_meshes_dir, save_dir]:
        os.makedirs(d, exist_ok=True)

    log_item("数据目录", data_dir)
    log_item("模型目录", model_dir)
    log_item("输出目录", save_dir)

    # 检查模型文件
    tgnet_fps_path = os.path.join(model_dir, 'tgnet_fps.h5')
    tgnet_bdl_path = os.path.join(model_dir, 'tgnet_bdl.h5')
    
    if not os.path.exists(tgnet_fps_path) or not os.path.exists(tgnet_bdl_path):
        log_error("模型文件缺失，请检查路径。")
        return

    # 扫描文件
    supported_extensions = ['*.obj', '*.stl', '*.ply', '*.off']
    model_files = []
    for ext in supported_extensions:
        model_files.extend(glob.glob(os.path.join(data_dir, ext)))
    model_files = list(set(model_files))
    
    if not model_files:
        log_warning(f"在 {data_dir} 未找到3D模型文件。")
        return
    else:
        log_success(f"找到 {len(model_files)} 个待处理文件")

    # 加载模型
    log_section("初始化模型")
    try:
        import torch
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            log_item("计算设备", f"GPU ({device_name})")
        else:
            log_item("计算设备", "CPU (速度较慢)")
        
        print(f"  {Style.BLUE}⏳ 正在加载 Neural Network Weights...{Style.ENDC}", end="\r")
        model = make_inference_pipeline('tgnet', [tgnet_fps_path, tgnet_bdl_path])
        pred_obj = ScanSegmentation(model)
        print(f"  {Style.GREEN}✔ Neural Network Weights 加载完成      {Style.ENDC}")
    except Exception as e:
        log_error(f"模型加载崩溃: {e}")
        return

    # ----------------------------
    # 第一阶段：格式标准化 (Preprocessing)
    # ----------------------------
    log_section("1. 格式标准化 (Preprocessing)")
    converted_files = []
    for i, model_file in enumerate(model_files):
        fname = os.path.basename(model_file)
        print(f"  [{i+1}/{len(model_files)}] 处理: {fname:<40}", end="")
        obj_file, is_converted = preprocess_model_file(model_file, converted_obj_dir)
        converted_files.append((obj_file, model_file))
        print(f"\r  [{Style.GREEN}OK{Style.ENDC}] 处理: {fname:<40} -> OBJ Ready")
    
    # ----------------------------
    # 第二阶段：去噪 (Denoising)
    # ----------------------------
    log_section("2. 自动去噪 (Auto Denoising)")
    print(f"  {Style.BLUE}>>> 正在调用 headless_denoise.py ...{Style.ENDC}")
    try:
        start_time = time.time()
        result = subprocess.run(
            [sys.executable, denoise_script_path, '--all'],
            check=True, capture_output=True, text=True
        )
        elapsed = time.time() - start_time
        log_success(f"去噪完成 (耗时 {elapsed:.1f}s)")
    except subprocess.CalledProcessError as e:
        log_error("去噪脚本执行失败，将使用原始文件继续。")
        if e.stderr: print(f"{Style.FAIL}{e.stderr}{Style.ENDC}")

    # ----------------------------
    # 第三阶段：方向对齐 (Alignment)
    # ----------------------------
    log_section("3. 方向对齐 (Orientation Alignment)")
    print(f"  {Style.BLUE}>>> 正在调用 rotate_direction.py ...{Style.ENDC}")
    try:
        start_time = time.time()
        result = subprocess.run(
            [sys.executable, align_script_path, "--all"],
            check=True, capture_output=True, text=True
        )
        elapsed = time.time() - start_time
        log_success(f"对齐完成 (耗时 {elapsed:.1f}s)")
    except subprocess.CalledProcessError as e:
        log_error("对齐脚本执行失败，将使用原始文件继续。")
        if e.stderr: print(f"{Style.FAIL}{e.stderr}{Style.ENDC}")

    # ----------------------------
    # 第四阶段：模型推理 (Inference)
    # ----------------------------
    log_section("4. 分割推理 (Inference)")
    
    for i, (converted_file, original_file) in enumerate(converted_files):
        # 寻找最佳输入源
        aligned_file_name = os.path.basename(converted_file)
        base_aligned_name = os.path.splitext(aligned_file_name)[0] + "_aligned.obj"
        aligned_file = os.path.join(aligned_meshes_dir, base_aligned_name)
        
        # 检查是否存在对齐文件
        if os.path.exists(aligned_file):
            segmentation_file = aligned_file
            src_type = "Aligned"
            # 使用对齐文件名作为JSON基础名
            json_base_name = os.path.splitext(base_aligned_name)[0]
        else:
            segmentation_file = converted_file
            src_type = "RawConv"
            # 回退到原始文件名
            json_base_name = os.path.basename(original_file).split('.')[0]
        
        output_file = os.path.join(save_dir, f"{json_base_name}_results.json")
            
        # 使用适当的名称显示
        display_name = os.path.basename(original_file).split('.')[0]
        print(f"  [{i+1}/{len(converted_files)}] 正在推理: {Style.BOLD}{display_name}{Style.ENDC} ({src_type})...")
        
        try:
            start_time = time.time()
            # 禁止底层库的大量打印干扰 UI (可选，视需求而定)
            pred_obj.process(segmentation_file, output_file)
            elapsed = time.time() - start_time
            print(f"      └─ {Style.GREEN}成功{Style.ENDC} -> {os.path.basename(output_file)} ({elapsed:.2f}s)")
        except Exception as e:
            print(f"      └─ {Style.FAIL}失败{Style.ENDC}: {str(e)}")
            import traceback
            # traceback.print_exc() # 调试时可打开

    log_section("处理摘要")
    print(f"  OBJ 转换目录 : {converted_obj_dir}")
    print(f"  对齐网格目录 : {aligned_meshes_dir}")
    print(f"  JSON 结果目录: {save_dir}")
    log_success("所有任务执行完毕！")

    # ----------------------------
    # 指令输出 (保持纯文本)
    # ----------------------------
    print("\n\n")
    print("=" * 20 + " LINUX 可视化与投影指令 " + "=" * 20)
    
    for converted_file, original_file in converted_files:
        aligned_file_name = os.path.basename(converted_file)
        base_aligned_name = os.path.splitext(aligned_file_name)[0] + "_aligned.obj"
        aligned_file = os.path.join(aligned_meshes_dir, base_aligned_name)
        
        # 定义原始文件的基本名称
        base_name = os.path.basename(original_file).split('.')[0]
        
        # 根据使用的文件类型决定JSON文件名
        if os.path.exists(aligned_file):
            # 使用对齐文件名作为JSON基础名
            json_base_name = os.path.splitext(base_aligned_name)[0]
        else:
            # 回退到原始文件名
            json_base_name = base_name
        
        json_output = os.path.join(save_dir, f"{json_base_name}_results.json")
        
        if os.path.exists(json_output):
            # 构建云服务器上的路径
            cloud_aligned_mesh = f"/root/autodl-tmp/zac/ToothSeg/AlignedMeshes/{base_aligned_name}"
            cloud_json_path = f"/root/autodl-tmp/zac/ToothSeg/ResultJson/{json_base_name}_results.json"
            cloud_output_ply = f"/root/autodl-tmp/zac/ToothSeg/{base_name}_colored_model.ply"
            
            print(f"\n[ 文件: {base_name} ]")
            print("# 1. 可视化 (生成PLY)")
            print(f"python /root/autodl-tmp/zac/ToothSeg/ToothGroupNetwork-main/simple_tooth_visualize.py \\")
            print(f"  --mesh_path \"{cloud_aligned_mesh}\" \\")
            print(f"  --pred_json_path \"{cloud_json_path}\" \\")
            print(f"  --output_file \"{cloud_output_ply}\"")
            
            print("# 2.生成纹理投影：python direct_obj_projection.py")
            print("# 3.生成深度：python depth_map_generate.py")

if __name__ == "__main__":
    main()