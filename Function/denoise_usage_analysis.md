# 去噪功能使用情况分析

## 结论：**去噪功能未被实际使用**

## 详细分析

### 1. 去噪流程设计
代码中虽然包含去噪阶段，但在**寻找最佳输入源**的逻辑中（第334-344行），只检查了两种文件：
- **对齐文件**：`AlignedMeshes` 目录下的 `_aligned.obj` 文件
- **转换文件**：`ConvertedOBJ` 目录下的原始转换OBJ文件
- **未检查去噪文件**：`DenoisedOBJ` 目录下的去噪后文件

### 2. 方向对齐流程
方向对齐脚本 (`rotate_direction.py`) 直接处理转换后的OBJ文件，而非去噪后的文件。

### 3. 推理输入源选择逻辑
```python
# 寻找最佳输入源
aligned_file_name = os.path.basename(converted_file)
base_aligned_name = os.path.splitext(aligned_file_name)[0] + "_aligned.obj"
aligned_file = os.path.join(aligned_meshes_dir, base_aligned_name)

if os.path.exists(aligned_file):
    segmentation_file = aligned_file
    src_type = "Aligned"
else:
    segmentation_file = converted_file
    src_type = "RawConv"
```

### 4. 去噪文件未被使用的原因
1. **代码逻辑缺失**：没有添加检查去噪文件的分支
2. **方向对齐优先**：对齐文件优先级最高，直接跳过其他中间文件
3. **目录结构设计问题**：去噪文件与对齐文件的命名关联不明确

### 5. 实际处理流程
```
原始模型 → 格式转换 (ConvertedOBJ) → 去噪 (DenoisedOBJ) → 方向对齐 (AlignedMeshes)
                   ↑                          ↑                     ↑
                   |                          |                     |
                   └──────────────────────────┴─────────────────────┴───────────┐
                                                                                ↓
                                                                      分割推理 (使用 Aligned 或 RawConv)
```

## 优化建议
1. **保持当前删除状态**：既然去噪功能未被使用，删除后可简化流程
2. **若需保留去噪**：需修改输入源选择逻辑，添加去噪文件检查
3. **重构目录结构**：建立清晰的文件转换链，确保每个阶段的输出都能被后续阶段使用

## 最终结论
去噪功能虽然被调用执行，但生成的去噪文件未被后续的方向对齐或分割推理环节使用，因此删除该功能不会影响程序的核心功能。