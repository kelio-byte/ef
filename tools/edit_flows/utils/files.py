import hashlib


def sha256(path):
    """作用：计算文件校验和。输入：文件路径。输出：SHA-256 十六进制字符串。"""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
