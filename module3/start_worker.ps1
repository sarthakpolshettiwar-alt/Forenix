Start-Process -FilePath "C:\envs\forenix_gpu\Scripts\python.exe" `
    -ArgumentList "-u module3\run_generation_worker.py" `
    -WorkingDirectory "c:\Users\Sarthak\OneDrive\Desktop\Forenix" `
    -RedirectStandardOutput "C:\Dataset\gen_out.log" `
    -RedirectStandardError "C:\Dataset\gen_err.log" `
    -WindowStyle Hidden

