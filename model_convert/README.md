# 模型转换

## 创建环境

```
pip install -r requirements.txt
```

## 导出模型（ONNX）
项目参考：https://github.com/hzwer/Practical-RIFE

在https://github.com/hzwer/Practical-RIFE/blob/main/inference_video.py 中增加如下代码:

```
flownet = model.flownet.cpu().eval()
dummy_input = torch.randn(1, 6, 768, 1280)
target_onnx_file = 'rife_x2_720p.onnx'
torch.onnx.export(flownet,
				  dummy_input,
				  target_onnx_file,
				  export_params=True,
				  opset_version=13,
				  do_constant_folding=True,
				  dynamic_axes={})
logger.info(f"Export model onnx to {target_onnx_file} finished")
```

下载https://drive.google.com/file/d/1gViYvvQrtETBgU1w8axZSsr7YUuw31uy/view 模型
修改IFNet_HDv3.py
```
#if training == False:
channel = x.shape[1] // 2
img0 = x[:, :channel]
img1 = x[:, channel:]

#flow, mask, feat = block[i](torch.cat((img0[:, :3], img1[:, :3], f0, f1, timestep), 1), None, scale=scale_list[i])
flow, mask, feat = block[i](torch.cat((img0[:, :3], img1[:, :3], f0, f1, timestep), 1), None, scale=self.scale_list[i])
```

导出成功后会生成'rife_x2_720p.onnx'模型.

## 动态onnx转静态
```
onnxsim rife_x2_720p.onnx  rife_x2_720p_sim.onnx --overwrite-input-shape=1,6,768,1280
```

## 转换模型（ONNX -> Axera）
使用模型转换工具 `Pulsar2` 将 ONNX 模型转换成适用于 Axera 的 NPU 运行的模型文件格式 `.axmodel`，通常情况下需要经过以下两个步骤：

- 生成适用于该模型的 PTQ 量化校准数据集
- 使用 `Pulsar2 build` 命令集进行模型转换（PTQ 量化、编译），更详细的使用说明请参考 [AXera Pulsar2 工具链指导手册](https://pulsar2-docs.readthedocs.io/zh-cn/latest/index.html)

### 下载量化数据集
```
bash download_dataset.sh
```
这个模型的输入2个3通道image合并的数据，需要将输入数据保存为.npy文件，再进行量化 

### 模型转换

#### 修改配置文件
 
检查`config.json` 中 `calibration_dataset` 字段，将该字段配置的路径改为上一步下载的量化数据集存放路径  

#### Pulsar2 build

参考命令如下：

```
pulsar2 build --input rife_x2_720p.onnx --config ./build_config.json --output_dir ./ourput --output_name rife_x2_720p.axmodel  --target_hardware AX650 --compiler.check 0

也可将参数写进json中，直接执行：
pulsar2 build --config ./build_config.json
```
