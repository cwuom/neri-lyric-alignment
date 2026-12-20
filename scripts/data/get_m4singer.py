"""Download M4Singer (the Google Drive link given in the authors' README). The URL contains &, which cannot be typed directly on a Windows command line."""
import sys

import fetch

URL = "https://drive.usercontent.google.com/download?id=1xC37E59EWRRFFLdG3aJkVqwtLDgtFNqW&export=download&confirm=t"
sys.argv = ["fetch.py", "get", URL, "data/m4singer.zip", "--conns", "32"]
fetch.main()
