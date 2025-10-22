import sys
import os
import glob

# 添加更详细的路径检查和设置
def setup_paths():
    # 尝试多个可能的项目根路径
    possible_roots = [
        '/root/autodl-tmp/zac/ToothSeg',  # 云服务器路径
        os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))  # 相对路径（适应任何环境）
    ]
    
    found_root = None
    tooth_group_network_path = None
    
    # 检查每个可能的根路径
    for root in possible_roots:
        tgn_path = os.path.join(root, 'ToothGroupNetwork-main')
        print(f"检查路径: {tgn_path}")
        if os.path.exists(tgn_path):
            found_root = root
            tooth_group_network_path = tgn_path
            print(f"找到有效的项目路径: {tgn_path}")
            break
    
    # 如果找不到有效的路径，尝试诊断
    if not found_root:
        print("错误: 找不到ToothGroupNetwork-main目录")
        # 尝试获取当前目录结构，帮助调试
        current_dir = os.getcwd()
        print(f"当前工作目录: {current_dir}")
        try:
            print("当前目录内容:")
            for item in os.listdir('.'):
                print(f"  - {item}")
            
            # 尝试列出父目录内容，进一步帮助调试
            print("父目录内容:")
            for item in os.listdir('..'):
                print(f"  - {item}")
                
            # 尝试列出祖父目录内容
            print("祖父目录内容:")
            for item in os.listdir('../..'):
                print(f"  - {item}")
                
        except Exception as e:
            print(f"无法列出目录内容: {e}")
        return None
    
    # 将ToothGroupNetwork-main添加到系统路径
    if tooth_group_network_path not in sys.path:
        sys.path.insert(0, tooth_group_network_path)
        print(f"已将路径添加到sys.path: {tooth_group_network_path}")
    
    # 将external_libs目录添加到系统路径（解决pointops等内部库依赖）
    external_libs_path = os.path.join(tooth_group_network_path, 'external_libs')
    if os.path.exists(external_libs_path) and external_libs_path not in sys.path:
        sys.path.insert(1, external_libs_path)
        print(f"已将外部库路径添加到sys.path: {external_libs_path}")
    
    # 检查pointops目录是否存在
    pointops_path = os.path.join(external_libs_path, 'pointops')
    if os.path.exists(pointops_path):
        print(f"找到pointops目录: {pointops_path}")
    else:
        print(f"警告: 找不到pointops目录: {pointops_path}")
    
    # 打印当前sys.path，帮助调试
    print("当前Python路径:")
    for path in sys.path[:6]:  # 增加显示更多路径
        print(f"  - {path}")
    if len(sys.path) > 6:
        print(f"  - ... 还有{len(sys.path) - 6}个路径")
    
    return found_root  # 返回找到的项目根路径

# 检查必要的依赖是否安装
def check_dependencies():
    missing_deps = []
    pointops_warning = False
    
    # 检查关键依赖
    deps_to_check = [
        ('torch', 'PyTorch'),
        ('sklearn', 'scikit-learn'),
        ('numpy', 'NumPy'),
        ('open3d', 'Open3D'),
        ('trimesh', 'trimesh')
    ]
    
    print("检查必要的Python依赖...")
    for imp_name, display_name in deps_to_check:
        try:
            __import__(imp_name)
            print(f"✓ {display_name} 已安装")
        except ImportError:
            missing_deps.append((imp_name, display_name))
            print(f"✗ {display_name} 未安装")
    
    # 检查pointops相关模块 - 这可能需要编译安装
    try:
        # 尝试导入pointops_cuda
        __import__('pointops_cuda')
        print("✓ pointops_cuda 已安装")
    except ImportError:
        pointops_warning = True
        print("✗ pointops_cuda 未安装 - 这可能需要编译")
    
    if missing_deps:
        print("\n检测到缺少依赖包！请运行以下命令安装所需依赖：")
        print("pip install scikit-learn numpy open3d trimesh")
        print("注意：对于PyTorch，请根据您的CUDA版本安装对应版本")
        print("例如：pip install torch==1.7.1")
        return False
    
    if pointops_warning:
        print("\n注意：pointops_cuda模块缺失")
        print("这是一个自定义CUDA扩展，可能需要编译安装：")
        print("1. 进入项目的external_libs/pointops目录")
        print("2. 运行: python setup.py install")
        print("注意：这需要CUDA环境和适当的编译工具")
        print("提示：如果只需要使用模型进行推理，可以尝试修改代码使用CPU模式")
    
    return True

def main():
    # 检查必要的依赖
    if not check_dependencies():
        print("请先安装缺失的依赖，然后再运行脚本。")
        return
    
    # 设置路径，获取项目根路径
    project_root = setup_paths()
    if not project_root:
        print("无法设置正确的路径，请检查项目结构。")
        return
    
    try:
        # 尝试导入模块
        from inference_pipelines.inference_pipeline_maker import make_inference_pipeline
        from predict_utils import ScanSegmentation
        print("成功导入所需模块")
    except ImportError as e:
        print(f"导入模块失败: {e}")
        
        # 针对特定的导入错误提供更具体的解决建议
        if 'pointops_cuda' in str(e):
            print("\n特定问题: pointops_cuda模块缺失")
            print("解决方法:")
            print("1. 编译安装pointops:")
            print("   cd /root/autodl-tmp/zac/ToothSeg/ToothGroupNetwork-main/external_libs/pointops")
            print("   python setup.py install")
            print("2. 确保您的环境中有CUDA和适当的编译工具")
        elif 'pointops' in str(e):
            print("\n特定问题: 找不到pointops模块")
            print("解决方法:")
            print("1. 检查external_libs/pointops目录是否存在")
            print("2. 手动将external_libs目录添加到Python路径")
        else:
            print("请检查以下几点:")
            print("1. ToothGroupNetwork-main目录是否存在")
            print("2. 目录结构是否正确")
            print("3. 是否已安装所有依赖")
        return
    
    # 配置路径 - 使用项目根路径构建相对路径，增强兼容性
    data_dir = os.path.join(project_root, 'Input')  # 输入数据目录
    model_dir = os.path.join(project_root, '3dteethseg', 'ckpts(new)')  # 模型目录
    save_dir = os.path.join(project_root, 'ResultJson')  # 结果保存目录
    
    # 检查数据目录
    if not os.path.exists(data_dir):
        print(f"警告: 数据目录不存在 - {data_dir}")
    else:
        print(f"数据目录: {data_dir}")
    
    # 模型路径
    tgnet_fps_path = os.path.join(model_dir, 'tgnet_fps.h5')
    tgnet_bdl_path = os.path.join(model_dir, 'tgnet_bdl.h5')
    
    # 检查模型文件是否存在
    if not os.path.exists(tgnet_fps_path):
        print(f"错误：找不到FPS模型文件 {tgnet_fps_path}")
        return
    if not os.path.exists(tgnet_bdl_path):
        print(f"错误：找不到BDL模型文件 {tgnet_bdl_path}")
        return
    
    print(f"找到模型文件:")
    print(f"  - FPS模型: {tgnet_fps_path}")
    print(f"  - BDL模型: {tgnet_bdl_path}")
    
    # 创建结果保存目录
    os.makedirs(save_dir, exist_ok=True)
    print(f"结果将保存到: {save_dir}")
    
    # 获取所有obj文件
    obj_files = glob.glob(os.path.join(data_dir, '*.obj'))
    print(f"找到 {len(obj_files)} 个.obj文件待处理")
    if not obj_files:
        print(f"警告：在目录 {data_dir} 中没有找到.obj文件")
        return
    
    # 创建推理管道和分割对象
    print("正在加载tgnet模型...")
    try:
        # 尝试在GPU上运行
        import torch
        # 检查GPU是否可用，如果可用则使用GPU，否则回退到CPU
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"将使用GPU设备: {device}")
            print(f"CUDA设备名称: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device('cpu')
            print(f"警告: 未检测到可用GPU，将使用CPU: {device}")
            print("提示: 如果您的环境中有GPU但未被检测到，请确保正确安装了CUDA和cuDNN")
        
        # 尝试加载tgnet模型
        model = make_inference_pipeline('tgnet', [tgnet_fps_path, tgnet_bdl_path])
        pred_obj = ScanSegmentation(model)
        print("模型加载成功")
    except Exception as e:
        print(f"加载模型时出错: {e}")
        import traceback
        traceback.print_exc()
        
        # 针对pointops_cuda相关错误提供更具体的解决方案
        if 'pointops_cuda' in str(e):
            print("\n解决方案:")
            print("1. 编译安装pointops CUDA扩展:")
            print("   cd /root/autodl-tmp/zac/ToothSeg/ToothGroupNetwork-main/external_libs/pointops")
            print("   python setup.py install")
            print("2. 或者尝试修改ToothGroupNetwork代码，移除对pointops_cuda的依赖")
            print("3. 或者尝试使用其他不需要CUDA扩展的模型，如pointnet或dgcnn")
        return
    
    # 处理每个obj文件
    for i, obj_file in enumerate(obj_files):
        print(f"处理文件 {i+1}/{len(obj_files)}: {obj_file}")
        
        # 生成输出文件名
        base_name = os.path.basename(obj_file).split('.')[0]
        output_file = os.path.join(save_dir, f"{base_name}_results.json")
        
        try:
            # 执行分割
            pred_obj.process(obj_file, output_file)
            print(f"成功保存结果到: {output_file}")
        except Exception as e:
            print(f"处理文件时出错: {obj_file}")
            print(f"错误信息: {str(e)}")
            import traceback
            traceback.print_exc()
    
    print("所有文件处理完成！")

if __name__ == "__main__":
    main()