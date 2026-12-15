from pathlib import Path
from utils import load_clean, split

if __name__ == '__main__':
    data_dir = Path(__file__).resolve().parent / 'data'
    _, ratings = load_clean(data_dir)
    split(ratings, out_dir=data_dir / 'split')
