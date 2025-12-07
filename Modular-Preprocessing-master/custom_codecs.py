from numcodecs.abc import Codec
import imagecodecs

class JPEGXLCodec(Codec):
    codec_id = 'jpegxl'

    def __init__(self, level=7):
        self.level = level
    
    def encode(self, buf):
        return imagecodecs.jpegxl_encode(buf, level=self.level)
    
    def decode(self, buf, out=None):
        return imagecodecs.jpegxl_decode(buf, out=out)
    
    def get_config(self):
        return {'id': self.codec_id, 'level': self.level}