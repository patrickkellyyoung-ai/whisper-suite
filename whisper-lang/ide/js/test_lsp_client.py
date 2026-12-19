import os

def test_file_existence():
    target_file = r'C:\Users\Kelly\Desktop\Projects\whisper_lang\ide\js\lsp_client.js'
    search_string = 'class LSPClient'
    
    if not os.path.exists(target_file):
        return False
    
    try:
        with open(target_file, 'r', encoding='utf-8') as f:
            content = f.read()
            if search_string in content:
                return True
    except Exception:
        return False
        
    return False

if __name__ == "__main__":
    if test_file_existence():
        print("LSP_BRIDGE_OK")
    else:
        exit(1)
