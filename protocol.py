"""设备端与中心站之间的消息格式（传输层的接口定义）。

一行一个 JSON，UTF-8 编码，用换行符分帧。选 JSON Lines 而不是二进制协议，
是因为调试时可以直接用 telnet 看，而且融合阶段本来就要按字段读，不差这点带宽。

消息类型：
    hello  设备上线，带标定信息、坐标系指纹与可选的 H/foot 参数（供多视角协方差融合）
    frame  一帧的处理结果（只传结果，不传视频；可选 frame_size 供分辨率缩放）
    thumb  可选，320 宽 JPEG 的 base64，供前端分屏显示
"""
import json

DEFAULT_PORT = 9000

# 单行 JSON 的最大字节数，防止异常/恶意连接无限缓冲
MAX_LINE_BYTES = 1024 * 1024

# 数据合成的时间窗。10 FPS 的系统里 100 ms 足够把不同设备的同一时刻观测归到一组。
WINDOW_SEC = 0.1


def encode(msg):
    """字典 -> 一行 bytes。"""
    return (json.dumps(msg, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')


def decode(line):
    """一行 bytes -> 字典。"""
    return json.loads(line.decode('utf-8'))


def world_hash(world_points, ndigits=3):
    """坐标系指纹：按输入顺序对四个世界控制点取整后做指纹。

    保留角点顺序，所以「角点对应反了」也会得到不同指纹。
    两台设备的 world_hash 不同，说明它们映射到的不是同一个地面坐标系，
    融合出来的坐标没有可比性，必须重标。这个检查比事后看误差靠谱得多。
    """
    import hashlib
    pts = [(round(float(x), ndigits), round(float(y), ndigits)) for x, y in world_points]
    raw = ';'.join('%.*f,%.*f' % (ndigits, x, ndigits, y) for x, y in pts)
    return hashlib.md5(raw.encode('utf-8')).hexdigest()[:12]
