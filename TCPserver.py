import socket
import json
import zlib
import numpy as np
import cv2
import time
import logging
from datetime import datetime
import os


# 设置日志
def setup_logger():
    logger = logging.getLogger("TCPServer")
    logger.setLevel(logging.INFO)

    # 创建logs目录
    if not os.path.exists('logs'):
        os.makedirs('logs')

    # 文件日志 - 按日期分割
    file_handler = logging.FileHandler(
        f"logs/server_{datetime.now().strftime('%Y%m%d')}.log",
        encoding='utf-8'
    )
    file_handler.setLevel(logging.INFO)

    # 控制台日志
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # 日志格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


class TCPServer:
    def __init__(self, host='0.0.0.0', port=8080, max_buffer_size=5 * 1024 * 1024):  # 5MB buffer
        self.host = host
        self.port = port
        self.max_buffer_size = max_buffer_size
        self.logger = setup_logger()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port))
        self.sock.listen(5)  # 增加等待队列长度
        self.logger.info(f"Server started, listening on {host}:{port}")

        # 创建数据存储目录
        if not os.path.exists('received_data'):
            os.makedirs('received_data')

        # 图像显示窗口
        cv2.namedWindow('Received Image', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Received Image', 800, 600)

    def start(self):
        try:
            while True:
                conn, addr = self.sock.accept()
                self.logger.info(f"Connection established from {addr[0]}:{addr[1]}")
                try:
                    # 设置接收超时（10秒）
                    conn.settimeout(10.0)

                    # 接收完整数据
                    data = b''
                    while True:
                        chunk = conn.recv(4096)
                        if not chunk:
                            break
                        data += chunk
                        # 检查数据是否完整（以'|'结束）
                        if b'|' in data:
                            break
                        # 防止接收过多数据
                        if len(data) > self.max_buffer_size:
                            self.logger.warning("Buffer overflow, closing connection")
                            break

                    if not data:
                        self.logger.warning("Received empty data")
                        continue

                    try:
                        decoded = data.decode()
                    except UnicodeDecodeError:
                        self.logger.error("Data decoding error")
                        conn.send(b"NAK")
                        continue

                    # 分割数据和CRC校验码
                    parts = decoded.split('|')
                    if len(parts) < 2:
                        self.logger.warning("Invalid data format")
                        conn.send(b"NAK")
                        continue

                    # 最后一部分是CRC，其余是JSON
                    json_str = '|'.join(parts[:-1])
                    crc_received = parts[-1]

                    # 计算CRC
                    crc_calculated = zlib.crc32(json_str.encode()) & 0xFFFFFFFF

                    if crc_received == f"{crc_calculated:08x}":
                        conn.send(b"ACK")
                        try:
                            packet = json.loads(json_str)
                            self.process_data(packet)
                        except json.JSONDecodeError:
                            self.logger.error("JSON decoding error")
                    else:
                        self.logger.warning(f"CRC mismatch: received {crc_received}, calculated {crc_calculated:08x}")
                        conn.send(b"NAK")
                except socket.timeout:
                    self.logger.warning("Connection timeout")
                except Exception as e:
                    self.logger.error(f"Connection error: {str(e)}", exc_info=True)
                finally:
                    conn.close()
                    self.logger.info(f"Connection from {addr[0]}:{addr[1]} closed")
        except KeyboardInterrupt:
            self.logger.info("Server shutdown by user")
        except Exception as e:
            self.logger.critical(f"Server critical error: {str(e)}", exc_info=True)
        finally:
            self.sock.close()
            cv2.destroyAllWindows()
            self.logger.info("Server shutdown complete")

    def process_data(self, data):
        try:
            # 图像数据转换
            img_bytes = bytes.fromhex(data['image'])
            nparr = np.frombuffer(img_bytes, dtype=np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if img is None:
                self.logger.error("Failed to decode image")
                return

            timestamp = data['timestamp']
            class_id = data['class_id']
            confidence = data['confidence']

            # 显示接收信息
            self.logger.info(f"Received: Class {class_id} with confidence {confidence:.4f}")

            # 显示图像
            display_img = img.copy()
            cv2.putText(
                display_img,
                f"Class: {class_id} | Conf: {confidence:.4f}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 0), 2
            )
            cv2.putText(
                display_img,
                f"Timestamp: {datetime.fromtimestamp(timestamp / 1000).strftime('%Y-%m-%d %H:%M:%S')}",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 255), 2
            )

            cv2.imshow('Received Image', display_img)
            cv2.waitKey(1)  # 允许OpenCV更新显示

            # 保存图像和元数据
            filename = f"received_data/{timestamp}_{class_id}_{confidence:.4f}.jpg"
            cv2.imwrite(filename, img)

            # 保存元数据
            with open(f"received_data/{timestamp}_{class_id}_{confidence:.4f}.json", 'w') as f:
                json.dump(data, f, indent=2)

            self.logger.info(f"Saved data to {filename}")

        except Exception as e:
            self.logger.error(f"Data processing error: {str(e)}", exc_info=True)


if __name__ == "__main__":
    server = TCPServer(host='0.0.0.0', port=8080)
    server.start()