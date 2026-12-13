"""Opt-in SYNTHETIC browser fixture; temp files only, never a real pilot import."""
import argparse,json
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image,ImageDraw
from ..import_rgb import import_images
from ..server import create_server


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=8791);p.add_argument('--receipt',type=Path,required=True);a=p.parse_args()
    with TemporaryDirectory(prefix='TOTET-SYNTHETIC-V2-') as tmp:
        root=Path(tmp);source=root/'SYNTHETIC-input';source.mkdir()
        for index in (1,2):
            image=Image.new('RGB',(640,360),(30,50,70));draw=ImageDraw.Draw(image);draw.text((15,15),f'SYNTHETIC UI TEST ONLY - FRAME {index}',fill='white');draw.ellipse((100,100,230,270),fill=(180,index*50,45));draw.line((165,100,210,65,280,75),fill=(50,210,80),width=9);image.save(source/f'SYNTHETIC-frame{index}.png')
        bundle=root/'SYNTHETIC-bundle';import_images(source,bundle,data_kind='SYNTHETIC_TEST');server=create_server(bundle,a.port,allow_synthetic=True);server.timeout=.3
        a.receipt.parent.mkdir(parents=True,exist_ok=True);a.receipt.write_text(json.dumps({'data_kind':'SYNTHETIC_TEST','temporary_root':tmp,'bundle_root':str(bundle),'port':server.server_port},indent=2),encoding='utf-8')
        print(f'SYNTHETIC ONLY http://127.0.0.1:{server.server_port}/; create {root / "STOP"} to stop',flush=True)
        try:
            while not (root/'STOP').exists():server.handle_request()
        finally:server.server_close()


if __name__=='__main__':main()
