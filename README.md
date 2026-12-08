# PyTorch XPU on Windows

This project contains a PyTorch renderer and a small neural network benchmark for an Intel GPU.

## Local paths

| Path | Purpose |
| --- | --- |
| `C:\Users\mohan\git\pytorch-xpu` | Git repository and working directory |
| `C:\Users\mohan\git\pytorch-xpu\pillow.py` | 4×4 image renderer |
| `C:\Users\mohan\git\pytorch-xpu\m.py` | XPU forward-pass benchmark |
| `C:\Users\mohan\git\.venv-xpu` | Virtual environment beside the repository |
| `C:\Users\mohan\git\.venv-xpu\Scripts\python.exe` | Python interpreter for this project |
| `C:\Users\mohan\AppData\Local\Programs\Python\Python314\python.exe` | Base Python installation on this machine |

The scripts were originally placed inside `.venv-xpu`. Edit the copies in `pytorch-xpu` so Git can track your changes and the source files stay available when you recreate the environment.

## Set up the environment

Use Windows 11, 64-bit Python 3.14, and a supported Intel GPU with its Windows graphics driver installed. This machine uses Python **3.14.10** and an **Intel Arc B390**. If Python is installed elsewhere, update `$basePython` to its full path. [PyTorch Intel GPU setup guide](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html)

Open PowerShell. Keep the repository at the path shown above and run these commands to create the sibling venv and install the versions used here. If the venv already exists, skip its creation command.

```powershell
$basePython = "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe"
& $basePython --version

Set-Location 'C:\Users\mohan\git\pytorch-xpu'
& $basePython -m venv ..\.venv-xpu
$xpuPython = '..\.venv-xpu\Scripts\python.exe'

& $xpuPython -m pip install 'torch==2.15.0+xpu' --index-url https://download.pytorch.org/whl/xpu
& $xpuPython -m pip install 'Pillow==13.0.0' 'numpy==2.5.4'
```

## Verify and run

From the repository root, verify that PyTorch can put a tensor on the GPU, then run the renderer and benchmark.

```powershell
& $xpuPython -c "import sys, torch; print(sys.executable); print(torch.__version__); assert torch.xpu.is_available(), 'XPU not available'; print(torch.xpu.get_device_name()); print(torch.ones(1, device='xpu').device)"
& $xpuPython .\pillow.py
& $xpuPython .\m.py
```

The renderer writes `C:\Users\mohan\git\pytorch-xpu\render_4x4_xpu.png` at **2880 × 2160**. Git ignores the generated PNG.

The commands above use the venv interpreter directly. To activate the venv in PowerShell, run `..\.venv-xpu\Scripts\Activate.ps1` from the repository root. You can then use `python .\pillow.py` and `python .\m.py`. Run `deactivate` when finished.
