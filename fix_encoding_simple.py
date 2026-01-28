import pandas as pd
import os

def fix_encoding():
    """Fix CSV encoding issues without external dependencies"""
    
    input_file = 'Sample - Superstore.csv'
    output_file = 'Sample - Superstore_utf8.csv'
    
    if not os.path.exists(input_file):
        print(f"File '{input_file}' not found!")
        print("Files in current directory:")
        for f in os.listdir('.'):
            print(f"  - {f}")
        return
    
    print(f"Processing: {input_file}")
    print(f"Output: {output_file}")
    
    # Try different encodings
    encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252', 'utf-16', 'ascii', 'windows-1252']
    
    successful_encoding = None
    df = None
    
    # First, let's try to read the file with different encodings
    for encoding in encodings:
        try:
            print(f"Trying {encoding} encoding...")
            df = pd.read_csv(input_file, encoding=encoding, nrows=5)
            successful_encoding = encoding
            print(f"Successfully read first 5 rows with {encoding}")
            print(f"   Columns: {list(df.columns)}")
            print(f"   Sample data:")
            print(df.head())
            break
        except Exception as e:
            print(f"Failed with {encoding}: {str(e)[:50]}...")
            continue
    
    if successful_encoding is None:
        print("\n All encodings failed. Trying with error handling...")
        try:
            df = pd.read_csv(input_file, encoding='utf-8', errors='replace')
            successful_encoding = 'utf-8 with error handling'
            print("Loaded with error handling (non-UTF-8 characters replaced)")
        except Exception as e:
            print(f"Even error handling failed: {e}")
            return
    
    # Now read the entire file with the successful encoding
    try:
        if successful_encoding == 'utf-8 with error handling':
            df = pd.read_csv(input_file, encoding='utf-8', errors='replace')
        else:
            df = pd.read_csv(input_file, encoding=successful_encoding)
        
        print(f"\n File Statistics:")
        print(f"   Total rows: {len(df):,}")
        print(f"   Total columns: {len(df.columns)}")
        print(f"   Columns: {list(df.columns)}")
        print(f"   First few rows:")
        print(df.head())
        
        # Save with UTF-8 encoding
        df.to_csv(output_file, index=False, encoding='utf-8')
        print(f"\n Successfully saved as UTF-8: {output_file}")
        
        # Also save as Excel for backup
        excel_file = 'Sample - Superstore.xlsx'
        df.to_excel(excel_file, index=False)
        print(f"Saved as Excel backup: {excel_file}")
        
        # Create a cleaned version with only ASCII characters
        ascii_file = 'Sample - Superstore_ascii.csv'
        df_string = df.astype(str)
        # Remove any non-ASCII characters
        df_string = df_string.applymap(lambda x: x.encode('ascii', 'ignore').decode('ascii'))
        df_string.to_csv(ascii_file, index=False, encoding='utf-8')
        print(f"Saved ASCII-safe version: {ascii_file}")
        
        print("\n Now update your app.py to use one of these files:")
        print(f"   1. {output_file} (UTF-8)")
        print(f"   2. {ascii_file} (ASCII-safe)")
        print(f"   3. {excel_file} (Excel format)")
        
    except Exception as e:
        print(f"Error processing file: {e}")
    
    # Check the actual bytes of the file
    print("\n Analyzing file bytes...")
    try:
        with open(input_file, 'rb') as f:
            first_bytes = f.read(1000)  # Read first 1000 bytes
        
        print(f"First 100 bytes (hex): {first_bytes[:100].hex()}")
        print(f"First 100 bytes (ASCII): {first_bytes[:100]}")
        
        # Look for problematic characters
        print("\n Checking for non-ASCII characters in first 1000 bytes:")
        for i, byte in enumerate(first_bytes[:1000]):
            if byte > 127:  # Non-ASCII
                print(f"  Position {i}: Byte 0x{byte:02x} (decimal: {byte})")
                
    except Exception as e:
        print(f" Could not read file bytes: {e}")

if __name__ == '__main__':
    fix_encoding()