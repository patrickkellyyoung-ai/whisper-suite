import os

class MediaPreviewer:
    """
    A component for loading and displaying metadata for images, audio, and video files.
    """
    SUPPORTED_EXTENSIONS = {
        'image': {'.jpg', '.jpeg', '.png'},
        'audio': {'.mp3', '.wav'},
        'video': {'.mp4', '.mov'}
    }

    def __init__(self):
        self.all_supported = {ext for sub in self.SUPPORTED_EXTENSIONS.values() for ext in sub}

    def validate_file(self, file_path: str) -> bool:
        """Validates if the file extension is supported."""
        _, ext = os.path.splitext(file_path.lower())
        return ext in self.all_supported

    def get_metadata(self, file_path: str) -> dict:
        """
        Returns metadata for the file. 
        In a real implementation, this would use libraries like PIL or moviepy.
        For this component, it returns a mock structure.
        """
        if not self.validate_file(file_path):
            raise ValueError(f"Unsupported file format: {os.path.splitext(file_path)[1]}")

        ext = os.path.splitext(file_path.lower())[1]
        
        metadata = {
            "file_name": os.path.basename(file_path),
            "extension": ext,
            "type": None
        }

        if ext in self.SUPPORTED_EXTENSIONS['image']:
            metadata["type"] = "image"
            metadata["dimensions"] = "1920x1080"  # Mock
        elif ext in self.SUPPORT_EXTENSIONS_AUDIO(ext):
            metadata["type"] = "audio"
            metadata["duration"] = "00:03:00"  # Mock
        elif ext in self.SUPPORT_EXTENSIONS_VIDEO(ext):
            metadata["type"] = "video"
            metadata["duration"] = "00:10:00"  # Mock
            metadata["resolution"] = "1920x1080"  # Mock
            
        return metadata

    def SUPPORT_EXTENSIONS_AUDIO(self, ext):
        return self.SUPPORTED_EXTENSIONS['audio']

    def SUPPORT_EXTENSIONS_VIDEO(self, ext):
        return self.SUPPORTED_EXTENSIONS['video']

    def get_ui_placeholder(self, file_path: str) -> dict:
        """Provides a placeholder/mock display mechanism for the UI."""
        try:
            meta = self.get_metadata(file_path)
            return {
                "status": "success",
                "display_data": meta,
                "ui_component": f"<{meta['type'].upper()}_PREVIEW_WIDGET>"
            }
        except Exception as e:
            return {
                "status": "error",
                "message": str(e),
                "ui_component": "<ERROR_ICON>"
            }

def test_media_previewer():
    previewer = MediaPreviewer()

    # Test 1: Correct metadata extraction
    img_path = "test_image.png"
    meta = previewer.get_metadata(img_path)
    assert meta["type"] == "image"
    assert meta["file_name"] == "test_image.png"

    aud_path = "test_audio.mp3"
    meta_aud = previewer.get_metadata(aud_path)
    assert meta_aud["type"] == "audio"

    vid_path = "test_video.mp4"
    meta_vid = previewer.get_metadata(vid_path)
    assert meta_vid["type"] == "video"

    # Test 2: Error handling for unsupported formats
    bad_path = "test_file.txt"
    try:
        previewer.get_metadata(bad_path)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

    # Test 3: UI Placeholder
    ui_data = previewer.get_ui_placeholder("test_image.jpg")
    assert ui_data["status"] == "success"
    assert "IMAGE_PREVIEW_WIDGET" in ui_data["ui_component"]

    ui_err = previewer.get_ui_placeholder("invalid.exe")
    assert ui_err["status"] == "error"
    assert ui_err["ui_component"] == "<ERROR_ICON>"

    print("MEDIA_PREVIEWER_OK")

if __name__ == "__main__":
    test_media_previewer()
