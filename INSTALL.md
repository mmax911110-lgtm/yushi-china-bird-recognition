# 羽识 Yushi 1.2.0 安装指南

Windows 10/11 64 位。建议使用 NVIDIA 显卡；没有可用显卡时可以使用较慢的 CPU 模式。无需训练模型。完整应用包含固定的第四版 YOLO、双 BioCLIP、图鉴和鸟声功能。

## 推荐：图形安装器

**[点击这里直接下载 Windows 安装器：Yushi-1.2.0-Setup.exe](https://github.com/mmax911110-lgtm/yushi-china-bird-recognition/releases/download/v1.2.0/Yushi-1.2.0-Setup.exe)**

第一次安装按下面操作即可，无需另外安装 Python 或使用命令行。

1. **下载安装器。** 点击上方链接，将文件保存到电脑，例如 `E:\Downloads\Yushi`。如果从 [v1.2.0 发布页](https://github.com/mmax911110-lgtm/yushi-china-bird-recognition/releases/tag/v1.2.0) 下载，向下找到 **Assets**，若列表收起就点击展开，然后点击 `Yushi-1.2.0-Setup.exe`。`Source code (zip)` 和 `Source code (tar.gz)` 是开发源码；安装完整软件请选择 `.exe`。
2. **打开安装器。** 双击下载的 `Yushi-1.2.0-Setup.exe`。这个文件很小，因为它会在下一步联网下载完整软件和模型。
3. **选择安装位置。** 在“安装到新的空目录”一栏填入 `E:\Apps\Yushi-1.2.0`，也可以通过“浏览…”选择位置。目标磁盘建议至少有 **25 GiB 可用空间**；安装器默认位置在 C 盘，C 盘空间不足时请主动改到 E 盘。目标目录必须不存在或为空。
4. **开始安装。** 阅读条款后，勾选“我已阅读使用条款…”，保留“安装后创建桌面快捷方式”，点击 **“开始安装”**。保持联网，等待约 **5.2 GiB** 的完整文件下载、解压及校验结束。解压后的程序约 **8.8 GiB**，25 GiB 的建议空间还包含下载和解压期间的临时文件。
5. **打开软件。** 出现“安装完成。所有程序文件已通过 SHA-256 核验。”后，点击 **“打开羽识”**。以后可通过桌面快捷方式打开。首次加载识别模型需要一些时间。

安装器没有代码签名证书；请核对本仓库发布来源与发布页的 SHA-256。不要关闭系统安全保护。运行库包含 Python 和 CUDA 用户态组件，不安装或修改 NVIDIA 驱动。

### 自动下载失败时：手动下载后离线安装

在同一个 [v1.2.0 发布页](https://github.com/mmax911110-lgtm/yushi-china-bird-recognition/releases/tag/v1.2.0) 的 **Assets** 中，将下面 **8 个文件**保存到同一个文件夹，例如 `E:\Downloads\Yushi`：

```text
Yushi-1.2.0-Setup.exe
yushi-bird-1.2.0-windows-nvidia.json
yushi-bird-1.2.0-windows-nvidia.zip.part001
yushi-bird-1.2.0-windows-nvidia.zip.part002
yushi-bird-1.2.0-windows-nvidia.zip.part003
yushi-bird-1.2.0-windows-nvidia.zip.part004
yushi-bird-1.2.0-windows-nvidia.zip.part005
yushi-bird-1.2.0-windows-nvidia.zip.part006
```

等全部下载完成，保持文件名不变，再双击同文件夹里的 `.exe`，按上面第 3–5 步安装。安装器会优先使用并校验本地分卷，自动合并和解压；无需手动解压任何一个 `.partNNN` 文件。

## pip：安装发布的 wheel

已有 Python 3.11 或更高版本的用户可以运行：

```powershell
python -m pip install "https://github.com/mmax911110-lgtm/yushi-china-bird-recognition/releases/download/v1.2.0/yushi_china_bird_recognition-1.2.0-py3-none-any.whl"
yushi-bird install --home "E:\Apps\Yushi-1.2.0"
yushi-bird gui --home "E:\Apps\Yushi-1.2.0"
```

也可先手动下载 wheel，再运行 `python -m pip install .\yushi_china_bird_recognition-1.2.0-py3-none-any.whl`。`python -m yushi_bird` 与 `yushi-bird` 命令相同。

wheel 是小型安装／启动工具，不把近 9 GiB 的模型和运行库写进 Python 环境。`install` 下载并校验发布资产；已有完整 NVIDIA 文件夹可直接执行 `yushi-bird gui --home "你的NVIDIA目录"`，无需重下。发布分卷不包含个人识别输入、裁图、结果、数据库或缓存。

```powershell
# 已下载全部分卷时，完全离线安装
yushi-bird install --home "E:\Apps\Yushi-1.2.0" --local-files "E:\Downloads\Yushi" --accept-terms

# 检查安装文件（全量哈希需要一些时间）
yushi-bird doctor --home "E:\Apps\Yushi-1.2.0" --verify-files
```

本次按 GitHub 发布包安装，不发布到 PyPI；`pip install yushi-china-bird-recognition` 尚不可用。从源码安装工具可用 `python -m pip install .`。

## 第一次使用

导入照片／录音 → 开始识别 → 选中鸟框查看种名、学名和实际裁图。普通和分块检测使用同一个固定权重。顶部大按钮打开鸟类图鉴、观鸟档案和鸟声识别。图鉴有 1,343 种参考图片、833 种参考叫声与声谱图；其余参考叫声缺项。图鉴素材覆盖不代表测得全部鸟种的准确率。

## 已有用户与数据

安装器选择新的空目录，不覆盖旧 NVIDIA 文件夹或旧数据。已有程序无需重新安装，替换程序版本前保留原有 `data` 和 `outputs`。用户数据保存在所选安装目录中，复制或备份时一并保留。关闭窗口后再移动目录。卸载程序不会代替你判断哪些观鸟记录应删除；删除安装目录前自行备份个人记录。

## 使用条款

作者原创贡献限非商业用途，详见 [USAGE.md](USAGE.md)。第三方源码、权重、照片、录音分别遵循随包原许可和署名；作者声明不替代上游许可。图鉴媒体逐条来源在 `assets/guide/media_manifest.jsonl`。完整运行包包含其使用的第三方源码与许可。

## English quick start

Download `Yushi-1.2.0-Setup.exe` from the release page, or install the wheel using the URL above. Then run `yushi-bird install --home "E:\Apps\Yushi-1.2.0"` and `yushi-bird gui --home "E:\Apps\Yushi-1.2.0"`. Windows x64 is required for the complete application. The wheel is only an installer/launcher, not the model weights. PyPI publication is not part of this release. Installation preserves existing folders by requiring a new empty target. Original contributions are non-commercial; upstream terms remain applicable.
