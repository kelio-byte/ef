"""只占用物理GPU1；目标77%，给70%下限留少量余量。"""
from alive import occupy

if __name__ == '__main__':
    occupy(1, target_utilization=77)
