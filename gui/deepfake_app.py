import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import threading
import os
import cv2

# Import our modules
from processing.faceswap import FaceSwapper
from processing.video_utils import VideoProcessor
from processing.audio_gen import AudioGenerator
from talking_head.wav2lip_runner import run_wav2lip

class DeepFakeApp:
    def __init__(self, root):
        self.root = root
        self.root.title("DeepStudio Mini v2.0")
        self.root.geometry("1200x900")
        
        # Ensure folders exist
        os.makedirs("input", exist_ok=True)
        os.makedirs("output", exist_ok=True)
        
        # --- ORIGINAL DARK THEME ---
        self.colors = {
            "bg": "#121212",        # Main Window Background (Deep Dark)
            "panel": "#1E1E1E",     # Card/Panel Background
            "fg": "#F0F0F0",        # Primary Text
            "accent": "#007ACC",    # VS Code Blue Accent
            "success": "#28A745",
            "error": "#DC3545",
            "button": "#323232",
            "button_hover": "#3E3E3E"
        }
        
        style = ttk.Style()
        style.theme_use('clam')
        
        self.root.configure(bg=self.colors["bg"])
        
        # Global Styles
        style.configure("TFrame", background=self.colors["bg"])
        style.configure("Panel.TFrame", background=self.colors["panel"], relief="flat")
        
        # Labels
        style.configure("TLabel", background=self.colors["bg"], foreground=self.colors["fg"], font=("Segoe UI", 10))
        style.configure("Header.TLabel", font=("Segoe UI", 16, "bold"), foreground=self.colors["fg"], background=self.colors["bg"])
        style.configure("SubHeader.TLabel", font=("Segoe UI", 12, "bold"), foreground=self.colors["accent"], background=self.colors["panel"])
        style.configure("Panel.TLabel", background=self.colors["panel"], foreground=self.colors["fg"])

        # Buttons
        style.configure("TButton", 
                        background=self.colors["accent"], 
                        foreground="white", 
                        font=("Segoe UI", 10, "bold"), 
                        padding=10, 
                        borderwidth=0)
        style.map("TButton", 
                  background=[('active', "#005FA3"), ('disabled', '#555555')],
                  foreground=[('disabled', '#AAAAAA')])
                  
        style.configure("Secondary.TButton", background=self.colors["button"])
        style.map("Secondary.TButton", background=[('active', self.colors["button_hover"])])

        # Notebook (Tabs)
        style.configure("TNotebook", background=self.colors["bg"], borderwidth=0)
        style.configure("TNotebook.Tab", background=self.colors["panel"], foreground=self.colors["fg"], padding=[20, 10], font=("Segoe UI", 11))
        style.map("TNotebook.Tab", background=[('selected', self.colors["accent"])], foreground=[('selected', 'white')])
        
        # Progress Bar
        style.configure("Horizontal.TProgressbar", background=self.colors["accent"], troughcolor=self.colors["panel"], borderwidth=0)

        # ---------------------------
        
        # Main Layout
        main_container = ttk.Frame(root, style="TFrame")
        main_container.pack(fill='both', expand=True, padx=0, pady=0)
        
        self.notebook = ttk.Notebook(main_container)
        self.notebook.pack(expand=True, fill='both', padx=10, pady=10)
        
        # Init Processors
        self.swapper = FaceSwapper()
        self.video_proc = VideoProcessor()
        self.audio_gen = AudioGenerator()
        
        # Create Tabs
        self.create_image_tab()
        self.create_video_tab()
        self.create_voice_clone_tab()
        self.create_deepfake_video_tab()
        
        # Status Bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        self.status_bar_frame = tk.Frame(root, bg=self.colors["panel"], height=30)
        self.status_bar_frame.pack(side='bottom', fill='x')
        self.status_label = tk.Label(self.status_bar_frame, textvariable=self.status_var, 
                                     bg=self.colors["panel"], fg="#AAAAAA", font=("Consolas", 9), anchor='w', padx=10)
        self.status_label.pack(fill='both', expand=True)

    def create_image_tab(self):
        tab = ttk.Frame(self.notebook, style="TFrame")
        self.notebook.add(tab, text="Image Swap")
        
        wrapper = ttk.Frame(tab, style="TFrame")
        wrapper.pack(fill='both', expand=True, padx=40, pady=30)
        
        ttk.Label(wrapper, text="Neural Image Swapper", style="Header.TLabel").pack(anchor='w', pady=(0, 20))

        # Main Content Area - Split Columns
        content = ttk.Frame(wrapper)
        content.pack(fill='both', expand=True)
        
        # --- LEFT: Source ---
        card_source = ttk.Frame(content, style="Panel.TFrame", padding=15)
        card_source.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        ttk.Label(card_source, text="1. Source Face", style="SubHeader.TLabel").pack(anchor='w', pady=(0, 10))
        self.lbl_source = tk.Label(card_source, text="[Drop/Select Source]", bg="black", fg="#555", font=("Segoe UI", 9))
        self.lbl_source.pack(fill='both', expand=True, pady=10)
        ttk.Button(card_source, text="Select Source Image", style="Secondary.TButton", 
                   command=lambda: self.load_image('source')).pack(fill='x')

        # --- MIDDLE: Target ---
        card_target = ttk.Frame(content, style="Panel.TFrame", padding=15)
        card_target.pack(side='left', fill='both', expand=True, padx=10)
        
        ttk.Label(card_target, text="2. Target Image", style="SubHeader.TLabel").pack(anchor='w', pady=(0, 10))
        self.lbl_target = tk.Label(card_target, text="[Drop/Select Target]", bg="black", fg="#555", font=("Segoe UI", 9))
        self.lbl_target.pack(fill='both', expand=True, pady=10)
        ttk.Button(card_target, text="Select Target Image", style="Secondary.TButton", 
                   command=lambda: self.load_image('target')).pack(fill='x')

        # --- RIGHT: Result ---
        card_result = ttk.Frame(content, style="Panel.TFrame", padding=15)
        card_result.pack(side='left', fill='both', expand=True, padx=(10, 0))
        
        ttk.Label(card_result, text="3. Result", style="SubHeader.TLabel").pack(anchor='w', pady=(0, 10))
        self.lbl_result = tk.Label(card_result, text="[Result Preview]", bg="black", fg="#555", font=("Segoe UI", 9))
        self.lbl_result.pack(fill='both', expand=True, pady=10)
        
        # Action Bar
        action_bar = ttk.Frame(wrapper, style="TFrame")
        action_bar.pack(fill='x', pady=20)
        ttk.Button(action_bar, text="🚀 PERFOM SWAP", command=self.run_image_swap).pack(fill='x', ipady=5)

    def create_video_tab(self):
        tab = ttk.Frame(self.notebook, style="TFrame")
        self.notebook.add(tab, text="Video Swap")
        
        wrapper = ttk.Frame(tab, style="TFrame")
        wrapper.pack(fill='both', expand=True, padx=50, pady=40)
        
        ttk.Label(wrapper, text="Neural Video Swapper", style="Header.TLabel").pack(anchor='w', pady=(0, 30))

        # Form Layout
        form_card = ttk.Frame(wrapper, style="Panel.TFrame", padding=20)
        form_card.pack(fill='both', expand=True)

        # Source Image Row
        row1 = ttk.Frame(form_card, style="Panel.TFrame")
        row1.pack(fill='x', pady=10)
        ttk.Label(row1, text="Source Face (Image)", style="Panel.TLabel", width=20).pack(side='left')
        self.lbl_vid_source = ttk.Label(row1, text="No file selected", foreground="#888", style="Panel.TLabel")
        self.lbl_vid_source.pack(side='left', padx=10, fill='x', expand=True)
        ttk.Button(row1, text="Browse...", style="Secondary.TButton", width=15, 
                   command=lambda: self.select_file('vid_source')).pack(side='right')

        # Target Video Row
        row2 = ttk.Frame(form_card, style="Panel.TFrame")
        row2.pack(fill='x', pady=10)
        ttk.Label(row2, text="Target Video (.mp4)", style="Panel.TLabel", width=20).pack(side='left')
        self.lbl_vid_target = ttk.Label(row2, text="No file selected", foreground="#888", style="Panel.TLabel")
        self.lbl_vid_target.pack(side='left', padx=10, fill='x', expand=True)
        ttk.Button(row2, text="Browse...", style="Secondary.TButton", width=15, 
                   command=lambda: self.select_file('vid_target')).pack(side='right')

        # Spacer
        ttk.Frame(form_card, style="Panel.TFrame", height=20).pack()

        # Progress
        ttk.Label(form_card, text="Processing Status", style="Panel.TLabel").pack(anchor='w', pady=(10, 5))
        self.progress = ttk.Progressbar(form_card, orient='horizontal', length=100, mode='determinate')
        self.progress.pack(fill='x', pady=(0, 20))

        # Action
        self.btn_vid_run = ttk.Button(form_card, text="🎬 START VIDEO SWAP", command=self.run_video_swap_thread)
        self.btn_vid_run.pack(fill='x', ipady=5)

    def create_voice_clone_tab(self):
        tab = ttk.Frame(self.notebook, style="TFrame")
        self.notebook.add(tab, text="Voice Cloning")
        
        wrapper = ttk.Frame(tab, style="TFrame")
        wrapper.pack(fill='both', expand=True, padx=40, pady=30)
        
        ttk.Label(wrapper, text="Zero-Shot Voice Cloning", style="Header.TLabel").pack(anchor='w', pady=(0, 20))

        content = ttk.Frame(wrapper, style="TFrame")
        content.pack(fill='both', expand=True)

        # Left: Reference
        left_panel = ttk.Frame(content, style="Panel.TFrame", padding=20)
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        ttk.Label(left_panel, text="Reference Audio", style="SubHeader.TLabel").pack(anchor='w', pady=(0, 15))
        
        self.lbl_ref_voice = tk.Label(left_panel, text="Drag & Drop or Browse\n(.wav file)", 
                                      bg="#252525", fg="#888", font=("Segoe UI", 10), height=5, relief="flat")
        self.lbl_ref_voice.pack(fill='x', pady=(0, 15))
        
        ttk.Button(left_panel, text="📂 Load Reference Audio", style="Secondary.TButton", 
                   command=lambda: self.select_file('ref_voice')).pack(fill='x')

        # Right: Text
        right_panel = ttk.Frame(content, style="Panel.TFrame", padding=20)
        right_panel.pack(side='left', fill='both', expand=True, padx=(10, 0))
        
        ttk.Label(right_panel, text="Text to Speak", style="SubHeader.TLabel").pack(anchor='w', pady=(0, 15))
        
        self.clone_txt_entry = tk.Text(right_panel, height=8, bg="#252525", fg="white", 
                                       font=("Segoe UI", 11), borderwidth=0, padx=10, pady=10, insertbackground='white')
        self.clone_txt_entry.pack(fill='both', expand=True, pady=(0, 15))
        
        ttk.Button(right_panel, text="🎤 GENERATE SPEECH", command=self.run_voice_cloning).pack(fill='x', ipady=5)

    def create_deepfake_video_tab(self):
        tab = ttk.Frame(self.notebook, style="TFrame")
        self.notebook.add(tab, text="Deepfake Video")
        
        wrapper = ttk.Frame(tab, style="TFrame")
        wrapper.pack(fill='both', expand=True, padx=40, pady=30)
        
        ttk.Label(wrapper, text="Wav2Lip Video Generator", style="Header.TLabel").pack(anchor='w', pady=(0, 20))

        content = ttk.Frame(wrapper, style="TFrame")
        content.pack(fill='both', expand=True)

        # Left: Input Image
        left_panel = ttk.Frame(content, style="Panel.TFrame", padding=20)
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        ttk.Label(left_panel, text="Source Identity", style="SubHeader.TLabel").pack(anchor='w', pady=(0, 10))
        
        self.lbl_th_off = tk.Label(left_panel, text="[No Image Selected]", bg="black", fg="#555", font=("Segoe UI", 9))
        self.lbl_th_off.pack(fill='both', expand=True, pady=10)
        
        ttk.Button(left_panel, text="📂 Select Image", style="Secondary.TButton", 
                   command=lambda: self.select_file('th_off')).pack(fill='x')

        # Right: Script
        right_panel = ttk.Frame(content, style="Panel.TFrame", padding=20)
        right_panel.pack(side='left', fill='both', expand=True, padx=(10, 0))
        
        ttk.Label(right_panel, text="Script", style="SubHeader.TLabel").pack(anchor='w', pady=(0, 10))
        
        self.th_off_txt = tk.Text(right_panel, height=10, bg="#252525", fg="white", 
                                  font=("Segoe UI", 11), borderwidth=0, padx=10, pady=10, insertbackground='white')
        self.th_off_txt.pack(fill='both', expand=True, pady=(0, 15))
        
        ttk.Button(right_panel, text="🎬 GENERATE VIDEO", command=self.run_wav2lip_official).pack(fill='x', ipady=5)

    # --- Workers & Helpers ---

    def set_status(self, text, type_="info"):
        self.root.after(0, lambda: self._set_status_impl(text, type_))

    def _set_status_impl(self, text, type_):
        color = "#AAAAAA"
        if type_ == "success": color = self.colors["success"]
        elif type_ == "error": color = self.colors["error"]
        elif type_ == "processing": color = self.colors["accent"]
        
        self.status_var.set(text)
        self.status_label.config(fg=color)
        self.root.update_idletasks()

    def select_file(self, type_):
        path = filedialog.askopenfilename(initialdir="input")
        if not path: return
        
        name = os.path.basename(path)
        if type_ == 'vid_source':
            self.vid_source_path = path
            self.lbl_vid_source.config(text=name, foreground="white")
        elif type_ == 'vid_target':
            self.vid_target_path = path
            self.lbl_vid_target.config(text=name, foreground="white")
        elif type_ == 'ref_voice':
            self.ref_voice_path = path
            self.lbl_ref_voice.config(text=f"Selected: {name}", fg="white", bg=self.colors["panel"])
        elif type_ == 'th_off':
            self.th_off_img_path = path
            self.display_image_preview(path, self.lbl_th_off)

    def load_image(self, type_):
        path = filedialog.askopenfilename(initialdir="input", filetypes=[("Images", "*.jpg *.png *.jpeg")])
        if not path: return
        
        if type_ == 'source':
            self.img_source_path = path
            self.display_image_preview(path, self.lbl_source)
        elif type_ == 'target':
            self.img_target_path = path
            self.display_image_preview(path, self.lbl_target)

    def display_image_preview(self, path, label_widget):
        try:
            img = Image.open(path)
            img.thumbnail((400, 400))
            photo = ImageTk.PhotoImage(img)
            label_widget.config(image=photo, text="", bg="black")
            label_widget.image = photo
        except Exception:
            label_widget.config(text="Error Loading Image")

    # --- RUNNERS ---

    def run_image_swap(self):
        if not getattr(self, 'img_source_path', None) or not getattr(self, 'img_target_path', None):
            messagebox.showerror("Error", "Select Images")
            return
        self.set_status("Processing Neural Swap...", "processing")
        threading.Thread(target=self._run_image_swap_worker, daemon=True).start()

    def _run_image_swap_worker(self):
        try:
            res = self.swapper.swap_faces(cv2.imread(self.img_source_path), cv2.imread(self.img_target_path))
            out_path = os.path.join("output", "output_image.jpg")
            cv2.imwrite(out_path, res)
            
            def update_ui():
                img = Image.fromarray(cv2.cvtColor(res, cv2.COLOR_BGR2RGB))
                img.thumbnail((400, 400))
                photo = ImageTk.PhotoImage(img)
                self.lbl_result.config(image=photo, text="", bg="black")
                self.lbl_result.image = photo
                self.set_status("Image Swap Complete", "success")
                
            self.root.after(0, update_ui)
        except Exception as e:
            self.set_status("Swap Failed", "error")
            self.root.after(0, lambda: messagebox.showerror("Error", str(e)))

    def run_video_swap_thread(self):
        if not getattr(self, 'vid_source_path', None) or not getattr(self, 'vid_target_path', None): 
            messagebox.showerror("Error", "Select Files")
            return
        self.btn_vid_run.config(state='disabled')
        threading.Thread(target=self.process_video, daemon=True).start()

    def process_video(self):
        out_path = os.path.join("output", "output_video.mp4")
        self.set_status("Processing Neural Video Frames...", "processing")
        
        def update_prog(curr, total):
            val = (curr / total) * 100
            self.root.after(0, lambda: self.progress.configure(value=val))
            
        success, msg = self.video_proc.process_video_face_swap(self.vid_source_path, self.vid_target_path, out_path, update_prog)
        
        if success:
            self.set_status("Video Swap Processing Complete", "success")
            self.root.after(0, lambda: messagebox.showinfo("Success", f"Saved to {out_path}"))
        else:
            self.set_status(f"Error: {msg}", "error")
            
        self.root.after(0, lambda: self.btn_vid_run.config(state='normal'))

    def run_voice_cloning(self):
        text = self.clone_txt_entry.get("1.0", tk.END).strip()
        if not text or not getattr(self, 'ref_voice_path', None):
            messagebox.showerror("Error", "Provide text and reference audio.")
            return
        
        self.set_status("Cloning Voice...", "processing")
        threading.Thread(target=self._voice_cloning_worker, args=(text,), daemon=True).start()

    def _voice_cloning_worker(self, text):
        try:
            out = os.path.join("output", "cloned_voice.wav")
            success, msg = self.audio_gen.text_to_speech(text, out, speaker_wav=self.ref_voice_path)
            self.root.after(0, lambda: self._on_cloning_complete(success, msg))
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("System Error", str(e)))

    def _on_cloning_complete(self, success, msg):
        if success:
            self.set_status("Voice Cloning Complete", "success")
            messagebox.showinfo("Success", "Audio Saved")
        else:
            self.set_status("Cloning Failed", "error")
            messagebox.showerror("Error", msg)

    def run_wav2lip_official(self):
        text = self.th_off_txt.get("1.0", tk.END).strip()
        if not text or not getattr(self, 'th_off_img_path', None):
            messagebox.showerror("Error", "Select image and enter text")
            return
        
        self.set_status("Generating Deepfake Video...", "processing")
        threading.Thread(target=self._wav2lip_official_worker, args=(text, self.th_off_img_path), daemon=True).start()

    def _wav2lip_official_worker(self, text, img_path):
        try:
            audio_out = os.path.join("output", "audio_off.wav")
            success, msg = self.audio_gen.text_to_speech(text, audio_out)
            if not success: raise Exception(msg)
            
            final_out = os.path.join("output", "talking_head_wav2lip.mp4")
            run_wav2lip(img_path, audio_out, final_out)
            
            self.set_status("Deepfake Video Generated", "success")
            self.root.after(0, lambda: messagebox.showinfo("Success", f"Video Saved: {final_out}"))
        except Exception as e:
            self.set_status("Generation Failed", "error")
            self.root.after(0, lambda m=str(e): messagebox.showerror("Error", m))

    def on_close(self):
        if messagebox.askokcancel("Quit", "Close DeepStudio Mini?"):
            self.root.destroy()
            os._exit(0)

if __name__ == "__main__":
    root = tk.Tk()
    app = DeepFakeApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
