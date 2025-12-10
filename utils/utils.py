import os
import base64
import io
import re
from typing import List, Dict, Optional, Literal
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageDraw
import tkinter as tk
from tkinter import filedialog



def get_file_dialog_path(
    mode: Literal["open", "save"],
    title: str = "Select file",
    initial_dir: Optional[str] = None,
    filetypes: Optional[List[tuple[str, str]]] = None,
    default_extension: str = ""
) -> Optional[str]:
    """Open a file dialog and return the selected file path.
    
    Args:
        mode: Either 'open' or 'save' to specify the dialog type
        title: Dialog window title
        initial_dir: Initial directory to open the dialog in
        filetypes: List of (name, pattern) tuples for file filters
        default_extension: Default file extension to use if none is provided
        
    Returns:
        str: Selected file path or None if canceled
    """
    # Initialize Tkinter root window (hidden)
    root = tk.Tk()
    root.withdraw()
    
    # Set default filetypes if not provided
    if filetypes is None:
        filetypes = [("All files", "*.*")]
    
    # Set initial directory
    if initial_dir is None:
        initial_dir = os.getcwd()
    
    # Open the appropriate dialog
    try:
        if mode == "open":
            file_path = filedialog.askopenfilename(
                title=title,
                initialdir=initial_dir,
                filetypes=filetypes,
                defaultextension=default_extension
            )
        else:  # save mode
            file_path = filedialog.asksaveasfilename(
                title=title,
                initialdir=initial_dir,
                filetypes=filetypes,
                defaultextension=default_extension,
                confirmoverwrite=True
            )
        
        return file_path if file_path else None
    except Exception as e:
        print(f"Error in file dialog: {e}")
        return None
    finally:
        # Clean up Tkinter
        root.destroy()


def open_image(img):
    """
    Convert an image input to a PIL Image.

    Supported input types:
    - str: File path or Base64 string
    - bytes: Base64-encoded image
    - numpy.ndarray: OpenCV image or similar
    - PIL.Image.Image: Already a PIL image (returns as is)

    Args:
        img (str | bytes | np.ndarray | PIL.Image.Image): Image input.

    Returns:
        PIL.Image.Image: Converted PIL Image object.

    Raises:
        ValueError: If the input type is unsupported or the image cannot be processed.
    """
    # Case 1: Already PIL image
    if isinstance(img, Image.Image):
        return img

    # Case 2: Numpy array
    if isinstance(img, np.ndarray):
        return Image.fromarray(img)

    # Case 3: String input
    if isinstance(img, str):
        # Check if it's a file path
        if os.path.isfile(img):
            return Image.open(img).convert("RGB")
        # Otherwise, treat as base64
        try:
            img_data = base64.b64decode(img)
            return Image.open(io.BytesIO(img_data)).convert("RGB")
        except Exception:
            raise ValueError("Invalid string input. Must be file path or base64-encoded image.")

    # Case 4: Bytes (base64-encoded image)
    if isinstance(img, bytes):
        try:
            img_data = base64.b64decode(img)
            return Image.open(io.BytesIO(img_data)).convert("RGB")
        except Exception:
            raise ValueError("Invalid bytes input. Must be base64-encoded image.")

    raise ValueError("Unsupported input type. Provide a path, base64 string, bytes, PIL image, or numpy array.")




def filter_text(str:str):
    """
    Filters the text content to remove any unwanted characters or formatting.
    This is a placeholder function and should be implemented with actual filtering logic.
    """
    forbidden_chars = [ '```json', '```', '```json']
    for char in forbidden_chars:
        str = str.replace(char, '')
    return str.strip()