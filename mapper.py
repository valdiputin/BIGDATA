#!/usr/bin/env python3
import sys
import os
sys.path.append(os.getcwd())

try:
    from sam_infer import run_sam
except ImportError as e:
    sys.stderr.write(f"Loi import: {e}\n")
    sys.exit(1)

def main():
    for line in sys.stdin:
        img_path = line.strip()
        if not img_path or not os.path.exists(img_path): continue

        try:
            results = run_sam(img_path)
            if results:
                for res in results:
                    # Xuất: img_path \t x,y,w,h,score
                    print(f"{img_path}\t{res[0]},{res[1]},{res[2]},{res[3]},{res[4]}")
        except Exception as e:
            sys.stderr.write(f"Loi {img_path}: {e}\n")

if __name__ == "__main__":
    main()