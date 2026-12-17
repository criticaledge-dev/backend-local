# backend-local

EE 471 Mini Project 4 Task 1. This Flask service runs SmolLM2-360M-Instruct and Stable Diffusion 1.5 on the local machine. Each model loads on its first request and remains in memory for subsequent requests. Stable Diffusion uses CUDA with half precision when available and CPU with single precision otherwise. A cold cache requires Hugging Face access and enough disk space for the model weights.

## Start from Windows PowerShell

Run these commands in the repository directory with Python 3.13 installed.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe app.py
```

The default address is `http://127.0.0.1:5003`. For a physical phone on the same trusted network, run `.\.venv\Scripts\python.exe app.py --host 0.0.0.0` and configure Flutter to use `http://<PC-LAN-IP>:5003`. Allow TCP 5003 on the Windows private-network firewall if necessary. This development server has no authentication.

## API examples

`GET /health/` returns `{"status":"ok"}` without loading either model.

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:5003/health/'

$chat = @{ messages = @(@{ role = 'user'; content = 'Write an image prompt for a lighthouse.' }) } | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri 'http://127.0.0.1:5003/api/chat' -Method Post -ContentType 'application/json' -Body $chat

$image = @{ prompt = 'A red lighthouse on a rocky coast at dusk' } | ConvertTo-Json -Compress
Invoke-WebRequest -Uri 'http://127.0.0.1:5003/api/image' -Method Post -ContentType 'application/json' -Body $image -OutFile 'generated.png'
```

Chat returns a JSON `reply`. The `messages` array contains 1 to 9 alternating `user` and `assistant` messages, starts and ends with a user message, and accepts 1 to 2000 characters per message. Image generation returns `image/png` and accepts a prompt of 1 to 1000 characters. Invalid payloads return JSON errors with HTTP 400. Model loading or inference errors return HTTP 503. The first request may take longer while the weights load.
