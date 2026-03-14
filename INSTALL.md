# 四川大学 全口义齿自动化匹配项目 - 安装与配置说明

## 1. 项目简介
本项目用于3D牙齿分割与义齿匹配，基于深度学习模型对3D口扫数据进行自动牙齿分割，并为无牙颌患者匹配合适的义齿解决方案。

## 2. 环境要求
- **操作系统**：Linux (推荐Ubuntu 18.04+) 或 Windows
- **Python版本**：3.8
- **CUDA版本**：10.2+ (推荐，用于GPU加速)
- **CuDNN**：7.6+ (若使用GPU)

## 3. 安装步骤

### 3.1 项目结构
```
ToothSeg_9/
├── 3dteethseg/                    # 模型权重目录
│   └── ckpts(new)/                # 预训练模型
├── AlignedMeshes/                 # 方向对齐后的模型
├── ConvertedOBJ/                  # 格式转换后的模型
├── DenoisedOBJ/                   # 去噪后的模型
├── Function/                      # 核心功能脚本
├── Input/                         # 原始输入3D模型
├── JawPlaneOutput/                # 颌平面输出
├── ResultJson/                    # 分割结果JSON
├── ToothGroupNetwork-main/        # 牙齿分组网络核心代码
├── README.md                      # 项目说明
└── Requirements.txt               # 依赖列表
```

### 3.2 安装依赖包
```bash
# 创建并激活虚拟环境（可选但推荐）
conda create -n toothseg python=3.8
conda activate toothseg

# 安装依赖
pip install -r Requirements.txt
```

### 3.3 编译自定义CUDA扩展
```bash
cd ToothGroupNetwork-main/external_libs/pointops
python setup.py install
```

**注意**：
- 若使用CPU运行，可跳过此步骤
- 若编译失败，请确保CUDA和编译工具已正确安装

## 4. 数据准备

### 4.1 输入数据格式
支持以下3D模型格式：
- `.obj`
- `.stl`
- `.ply`
- `.off`

### 4.2 数据放置
将原始3D模型文件放入 `Input/` 目录

### 4.3 命名规则
文件名需包含 `upper` 或 `lower` 关键字，用于自动识别颌骨类型，例如：
- `5upper jaw.stl`
- `8lower jaw.stl`

## 5. 预训练模型

### 5.1 模型文件
确保以下模型文件存在于 `3dteethseg/ckpts(new)/` 目录：
- 主要模型：
  - `tgnet_fps.h5` (TGNet-FPS模型)
  - `tgnet_bdl.h5` (TGNet-BDL模型)
- 可选模型：
  - `pointnet.h5` (PointNet模型)
  - `pointnetpp.h5` (PointNet++模型)
  - `dgcnn.h5` (DGCNN模型)
  - `pointtransformer.h5` (PointTransformer模型)
  - `tsegnet.h5` (TSegNet模型)
  - `tsegnet_centroid.h5` (TSegNet-Centroid模型)

## 6. 运行说明

### 6.1 主分割流水线
```bash
python Function/tooth_segmentation.py
```

### 6.2 单独功能模块

#### 6.2.1 方向对齐
```bash
# 处理单个文件
python Function/rotate_direction.py --input 3upper jaw_processed.obj

# 处理所有文件
python Function/rotate_direction.py --all
```

#### 6.2.2 模型去噪
```bash
python Function/headless_denoise.py --file <文件名> --iterations 3 --lamb 0.5 --threshold 0.01
```

#### 6.2.3 生成表面投影
```bash
python Function/generate_surface.py --mesh_path <模型路径> --json_path <结果JSON路径> --dpi 600
```

### 6.3 可视化分割结果
```bash
python ToothGroupNetwork-main/simple_tooth_visualize.py \
  --mesh_path "AlignedMeshes/<文件名>_aligned.obj" \
  --pred_json_path "ResultJson/<文件名>_results.json" \
  --output_file "<文件名>_colored_model.ply"
```

## 7. 输出结果

### 7.1 分割结果
- 保存位置：`ResultJson/`
- 文件名格式：`{原文件名}_results.json`
- 包含信息：牙齿标签、实例ID、颌骨类型

### 7.2 对齐模型
- 保存位置：`AlignedMeshes/`
- 文件名格式：`{原文件名}_aligned.obj`

### 7.3 可视化结果
- 保存位置：项目根目录
- 文件名格式：`{原文件名}_colored_model.ply`

## 8. 配置参数

### 8.1 主脚本配置
在 `Function/tooth_segmentation.py` 中可调整：
- 支持的3D格式：`supported_extensions` 列表
- 模型类型：修改 `make_inference_pipeline` 函数的第一个参数
- 对齐脚本调用参数：调整 `subprocess.run` 命令

### 8.2 对齐脚本配置
在 `Function/rotate_direction.py` 中可调整：
- 输入目录：`INPUT_DIR`
- 输出目录：`OUTPUT_DIR`
- 对齐参数：`scaler` 和 `shifter`

## 9. 常见问题解决

### 9.1 CUDA相关问题
- **问题**：`pointops_cuda` 安装失败
- **解决**：确保CUDA环境正确配置，或使用CPU模式运行

### 9.2 模型文件缺失
- **问题**：找不到模型权重文件
- **解决**：检查 `3dteethseg/ckpts(new)/` 目录下是否存在所需模型文件

### 9.3 对齐文件未生成
- **问题**：`AlignedMeshes` 目录下没有对齐后的文件
- **解决**：确保 `DenoisedOBJ` 目录存在，或修改对齐脚本的输入目录

### 9.4 分割结果错误
- **问题**：分割结果不准确
- **解决**：检查输入模型是否包含 `upper`/`lower` 关键字，或调整模型参数

## 10. 技术栈

- **深度学习框架**：PyTorch 1.7.1
- **3D处理库**：trimesh、Open3D
- **点云处理**：pointops、pointnet2_utils
- **核心分割模型**：TGNet、PointNet、PointNet++、DGCNN、PointTransformer

## 11. 项目更新日志

- 修复了对齐文件命名不匹配问题
- 统一了流水线中文件命名格式
- 优化了依赖检查和路径配置
- 支持多种3D模型格式输入

## 12. 联系方式

如有问题，请联系项目维护人员。

---

**注意**：本项目为科研性质，使用前请确保符合相关法律法规和伦理规范。