# 四川大学 全口义齿自动化匹配项目

## 项目简介
该项目旨在学习已有的咬合正常口扫数据及正常牙列的特征点，分析无牙颌数据，为患者在已有数据中找到最适合的全口义齿解决方案。

## 项目结构
```
ToothSeg/
├── 3dteethseg/               # 牙齿分割模型
│   └── ckpts(new)/           # 预训练模型权重
├── AlignedMeshes/            # 对齐后的模型
├── ConvertedOBJ/             # 转换后的OBJ模型
├── DenoisedOBJ/              # 去噪后的模型
├── Function/                 # 核心功能模块
│   ├── depth_map_generate.py     # 深度图生成
│   ├── direct_obj_projection.py  # 直接OBJ投影
│   ├── generate_surface.py       # 曲面生成
│   ├── headless_denoise.py       # 无头去噪
│   ├── normal_map_generate.py    # 法线图生成
│   ├── pre_tsi.py                # 预处理
│   ├── rotate_direction.py       # 旋转方向
│   └── tooth_segmentation.py     # 牙齿分割
├── Function-b/               # 扩展功能模块
│   ├── depth_maps_both.py        # 双模型深度图生成
│   ├── import_and_convert.py     # 导入并转换模型
│   ├── normal_maps_both.py       # 双模型法线图生成
│   ├── project_models.py         # 模型投影
│   └── rotate_models.py          # 旋转模型
├── Input/                    # 输入模型目录
├── JawPlaneOutput/           # 颌平面输出
├── ResultJson/               # 结果JSON文件
├── ToothGroupNetwork-main/   # 牙齿分组网络
├── delete_files.py           # 文件清理工具
├── README.md                 # 项目说明
├── Requirements.txt          # 依赖列表
└── 说明.txt                  # 中文说明
```

## 核心功能

### 1. 模型导入与处理
- **import_and_convert.py**: 导入多种格式的3D模型并转换为OBJ格式
- **rotate_models.py**: 旋转模型以进行对齐

### 2. 模型投影
- **project_models.py**: 将3D模型投影为2D图像，支持透视投影和正交投影

### 3. 深度图与法线图生成
- **depth_maps_both.py**: 为牙列和无牙颌模型生成深度图
- **normal_maps_both.py**: 为牙列和无牙颌模型生成法线图

### 4. 牙齿分割
- 使用3dteethseg目录下的预训练模型进行牙齿分割

### 5. 文件管理
- **delete_files.py**: 清理项目中的临时文件，保留.gitkeep文件

## 实现思路

### 数据库建立
1. 通过牙齿分割确定牙齿的位置
2. 确定𬌗平面（上颌任意一门牙的尖点和两侧第一前磨牙靠近内侧的前尖点确定的平面）
3. 根据上颌在颌平面的投影建立正常牙齿数据库

### 无牙颌数据匹配
1. 分析口扫无牙颌数据的相关特征
2. 与数据库中有牙颌的特征进行匹配
3. 找到与之最匹配的正常牙齿数据

### 匹配思路
通过回归模型构建全口义齿与无牙颌的评分体系，进行回归分析以找到最佳匹配。

## 使用说明

### 1. 环境准备
```bash
pip install -r Requirements.txt
```

### 2. 基本工作流程
1. 将输入模型放入`Input/`目录
2. 运行`Function-b/import_and_convert.py`导入并转换模型
3. 运行`Function-b/rotate_models.py`旋转对齐模型
4. 运行`Function-b/project_models.py`生成模型投影
5. 运行`Function-b/depth_maps_both.py`生成深度图
6. 运行`Function-b/normal_maps_both.py`生成法线图

### 3. 文件清理
```bash
python delete_files.py
```

## 协作者注意
- 所有协作者需要在本地创建各自的分支，请勿直接修改main分支
- 提交代码前请确保所有依赖已更新到Requirements.txt
- 大型文件（如模型权重）请勿直接提交到仓库

## 模型说明
3dteethseg/ckpts(new)目录包含多种预训练的牙齿分割模型：
- dgcnn.h5
- pointnet.h5
- pointnetpp.h5
- pointtransformer.h5
- tgnet_bdl.h5
- tgnet_fps.h5
- tsegnet.h5
- tsegnet_centroid.h5
