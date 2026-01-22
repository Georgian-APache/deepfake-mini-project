import sys
import os


sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from gui.deepfake_app import DeepFakeApp
    import tkinter as tk
except ImportError as e:
    print(f"CRITICAL ERROR: Failed to import modules. {e}")
    
    input("Press Enter to exit...")
    sys.exit(1)

def main():
    try:
        root = tk.Tk()
         
        app = DeepFakeApp(root)
        root.mainloop()
    except Exception as e:
        print(f"Application crashed: {e}")
        input("Press Enter to exit...")

if __name__ == "__main__":
    main()
