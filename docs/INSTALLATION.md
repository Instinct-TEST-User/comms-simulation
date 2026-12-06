# Installation and execution

These commands are for Windows PowerShell. Run them from the Information Theory project root. The verified environment used Python 3.13.7 and checkpoint `d9cb66a31b86059d056dfb414bb18199adb9b55e`.

## Set up the environment

Create the environment if the project does not already have a working `.venv`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

The manifest pins NumPy 2.5.5, Pillow 13.0.0 and Streamlit 1.68.0. Package installation requires access to the configured Python package index. The runtime simulation uses local inputs.

## Launch the dashboard

```powershell
.\.venv\Scripts\python.exe -B -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open [the local dashboard](http://127.0.0.1:8501). Keep the server terminal open. If port 8501 is in use, choose another available port and update the URL below. Press **Ctrl+C** in the server terminal to stop it.

In a second PowerShell terminal, the health endpoint should return HTTP 200 with the body `ok`.

```powershell
Invoke-RestMethod http://127.0.0.1:8501/_stcore/health
```

## Run the complete tests

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

The documented checkpoint ran 151 passing tests. Streamlit interaction tests use local loopback communication, so run the suite in an environment that permits it.

## Accepted inputs and limits

Use typed text, a UTF-8 text file, or a PNG/JPEG image. The application enforces 16 MiB per input, 2,000,000 decoded image pixels and 2 MiB per logical frame. An input below its upload limit may still yield a frame above the frame limit. If that happens, reduce the image size or quality, or use a shorter text sample. For reproducible demonstrations, see [the demo guide](DEMO_GUIDE.md).
