Start-Process -FilePath "C:\envs\forenix_gpu\Scripts\python.exe" `
    -ArgumentList "module3\train_candidate_c2_lora.py" `
    -WorkingDirectory "C:\Users\Sarthak\OneDrive\Desktop\Forenix" `
    -RedirectStandardOutput "C:\Dataset\c2_out.log" `
    -RedirectStandardError "C:\Dataset\c2_err.log" `
    -WindowStyle Hidden

