import difflib

def get_diff_regions(func_before, func_after):
    # Split into lists
    before_lines = func_before.splitlines()
    after_lines = func_after.splitlines()
    
    # Get diff
    diff = difflib.unified_diff(before_lines, after_lines, n=3, fromfile="func_before.py", tofile="func_after.py")
    
    # Filter out lines that are file metadata (---, +++, or @@ lines)
    diff_lines = [line for line in diff if not (line.startswith("---") or line.startswith("+++"))]
    
    return "\n".join(diff_lines)
