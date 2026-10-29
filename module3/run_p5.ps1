Start-Process -FilePath "C:\envs\forenix_gpu\Scripts\python.exe" `
    -ArgumentList "-u module3\run_phase5_c1.py" `
    -WorkingDirectory "C:\Users\Sarthak\OneDrive\Desktop\Forenix" `
    -RedirectStandardOutput "C:\Dataset\p5_out.log" `
    -RedirectStandardError "C:\Dataset\p5_err.log" `
    -WindowStyle Hidden

