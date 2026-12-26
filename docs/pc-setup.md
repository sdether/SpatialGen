# Setting up the GPU PC (Windows + WSL2)

Target: RTX 4070 Ti (12 GB), driven over SSH from the Mac. Not yet run on this hardware.

## 1. Windows

1. Install the current NVIDIA driver in Windows. **Do not** install a Linux NVIDIA driver inside WSL.
2. In an admin PowerShell, install Ubuntu, then reboot:

   ```powershell
   wsl --install -d Ubuntu-22.04
   ```

3. Create `%UserProfile%\.wslconfig`. Mirrored networking needs Windows 11 22H2 or later.
   WSL only gets half the system RAM by default; raise `memory` to suit the machine.

   ```ini
   [wsl2]
   networkingMode=mirrored
   # memory=24GB
   ```

4. In an admin PowerShell, allow incoming SSH and restart WSL:

   ```powershell
   New-NetFirewallHyperVRule -Name WSL-SSH -DisplayName "WSL SSH" -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol TCP -LocalPorts 22
   wsl --shutdown
   ```

If Windows already runs its own SSH server, it will clash on port 22.

## 2. Ubuntu (inside WSL)

```bash
sudo apt update
sudo apt install -y openssh-server tmux git build-essential ffmpeg libgl1 libglib2.0-0 unzip
sudo systemctl enable --now ssh
nvidia-smi    # should list the 4070 Ti
```

WSL can shut down when idle, which drops SSH. Keep an Ubuntu window open.

## 3. SSH from the Mac

Run on the Mac, replacing `user` (the Ubuntu user) and `pc-address` (the PC's address):

```bash
ssh-keygen -t ed25519          # only if there is no key yet
ssh-copy-id user@pc-address
```

Add to `~/.ssh/config`:

```
Host gpu
  HostName pc-address
  User user
```

Check with `ssh gpu nvidia-smi`. It should not ask for a password
(if the key has a passphrase, run `ssh-add` first).

## 4. Code and Python environment (inside WSL)

Clone into the Linux home directory, not `/mnt/c`, which is much slower.

```bash
cd ~
git clone https://github.com/sdether/SpatialGen.git
cd SpatialGen
git checkout mac-mps          # skip if these changes are merged into main

curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env
uv venv --python 3.10 --seed .venv
source .venv/bin/activate

pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
# the extra pins avoid newer releases that break imports
pip install -r requirements.txt "kiui==0.2.14" "transformers==4.49.0" "huggingface_hub<0.30" \
    scikit-image opencv-python-headless
pip install --no-index --no-cache-dir pytorch3d \
    -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt231/download.html
```

The Gaussian splatting submodule is not needed to generate views.

## 5. Model and test data

```bash
huggingface-cli download manycore-research/SpatialGen-1.0 --local-dir spatialgen_ckpts
huggingface-cli download manycore-research/SpatialGen-Testset scenes.zip --repo-type dataset --local-dir ~/testset
unzip -q ~/testset/scenes.zip -d ~/testset
```

## 6. First run

```bash
bash scripts/infer_spatialgen_i2s_local.sh ~/testset scene_00000
```

This may run out of GPU memory on 12 GB. Memory-saving options are not written yet for CUDA.
