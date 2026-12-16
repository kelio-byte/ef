"""只占用物理GPU0；目标77%，给70%下限留少量余量。"""
from alive import occupy

if __name__ == '__main__':
    occupy(0, target_utilization=77)
