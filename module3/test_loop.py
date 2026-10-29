import time, sys
with open("C:/Dataset/test_loop.log", "w", encoding="utf-8") as f:
    f.write("Start\n")
    for i in range(5):
        f.write(f"tick {i}\n")
        f.flush()
        time.sleep(1)
    f.write("Done\n")
