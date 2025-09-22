# RIFE.axera
- RIFE DEMO on Axera
- for paper 'Real-Time Intermediate Flow Estimation for Video Frame Interpolation' (ECCV 2022)
- 支持python语言


- 目前支持  Python 语言 
- 预编译模型下载[models](https://github.com/wzf19947/PPOCR_v5/releases/download/v1.0.0/model.tar.gz)。如需自行转换请参考[模型转换](/model_convert/README.md)

## 支持平台

- [x] AX650N
- [ ] AX630C

## 模型转换

[模型转换](./model_convert/README.md)

## 上板部署

- AX650N 的设备已预装 Ubuntu22.04
- 以 root 权限登陆 AX650N 的板卡设备
- 链接互联网，确保 AX650N 的设备能正常执行 `apt install`, `pip install` 等指令
- 已验证设备：AX650N DEMO Board

### Python API 运行

#### Requirements

```
cd python
pip3 install -r requirements.txt
``` 

#### 运行

##### 基于 ONNX Runtime 运行  
可在开发板或PC运行 

在开发板或PC上，运行以下命令  
```  
cd python
python3 run_onnx.py --model ./rife_x2_720p.onnx --scale 2 --video ./video/demo.mp4
```
输出结果
``` 
input name: onnx::Slice_0
demo.mp4, 128.0 frames in total, 25.0FPS to 50.0FPS
The audio will be merged after interpolation process
 99%|██████████████████████████████████████▋| 127/128.0 [05:17<00:02,  2.50s/it]
``` 
![output](asserts/res_onnx.jpg)

##### 基于AXEngine运行  
在开发板上运行命令

```
cd python  
python3 run_axmodel.py --model ./rife_x2_720p.axmodel --video ./video/demo.mp4
```  
输出结果
``` 
[INFO] Available providers:  ['AxEngineExecutionProvider']
[INFO] Using provider: AxEngineExecutionProvider
[INFO] Chip type: ChipType.MC50
[INFO] VNPU type: VNPUType.DISABLED
[INFO] Engine version: 2.12.0s
[INFO] Model type: 2 (triple core)
[INFO] Compiler version: 4.2 77cdc0c2
input name: onnx::Slice_0
demo.mp4, 128.0 frames in total, 25.0FPS to 50.0FPS
The audio will be merged after interpolation process
 99%|██████████████████████████████████████▋| 127/128.0 [01:38<00:00,  1.29it/s]
``` 
![output](asserts/res_ax.jpg)


运行参数说明:  
| 参数名称 | 说明  |
| --- | --- | 
| --model | 模型路径 | 
| --video | 测试数据路径 | 

### Latency

#### AX650N

| model | latency(ms) |
|---|---|
|RIFE(720P)|200|

#### Reference
https://github.com/hzwer/ECCV2022-RIFE


## 技术讨论

- Github issues
- QQ 群: 139953715
