"""Loopback browser for still images. No capture server, session lease or camera routes."""

from http.server import ThreadingHTTPServer
from io import BytesIO
import logging
from urllib.parse import parse_qs, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from .image_dir import LABELS, overlay, png_bytes, review_artifacts
from .server import Handler, WEB

ASSETS = {'/': ('image-dir.html', 'text/html'), '/image-dir.js': ('image-dir.js', 'text/javascript'),
          '/image-dir.css': ('image-dir.css', 'text/css'), '/style.css': ('style.css', 'text/css')}


class ImageHandler(Handler):
    def do_GET(self):
        try:
            self.check_host()
            route = urlsplit(self.path)
            if route.path in ASSETS and not route.query:
                file, mime = ASSETS[route.path]
                return self.reply(200, (WEB/file).read_bytes(), mime+'; charset=utf-8')
            source = self.server.source
            if route.path == '/api/images' and not route.query:
                return self.reply(200, dict(source='image_dir', images=source.catalog(),
                                            harvest=source.harvest, labels=LABELS))
            parts = route.path.split('/')
            if len(parts) != 5 or parts[:3] != ['', 'api', 'images']:
                return self.reply(404, {'error': 'Unknown image directory route'})
            _, _, _, image_id, asset = parts
            if asset not in ('predictions', 'original', 'rgb.png', 'review', 'overlay.png', 'export.zip'):
                return self.reply(404, {'error': 'Unknown image asset'})
            args = parse_qs(route.query, strict_parsing=True, keep_blank_values=True)
            if set(args)-{'selected'} or ('selected' in args and len(args['selected']) != 1):
                raise ValueError('Expected at most one selected prediction')
            selected = args.get('selected', [None])[0]
            if asset == 'original':
                image, mime = source.original(image_id)
                return self.reply(200, image, mime, frame_id=image_id)
            if asset == 'export.zip':
                files, _ = review_artifacts(source, image_id, selected)
                archive = BytesIO()
                with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as zip_file:
                    for name, payload in files.items():
                        zip_file.writestr(name, payload)
                return self.reply(200, archive.getvalue(), 'application/zip', frame_id=image_id)
            with source.lock:
                rgb, result = source.image(image_id)
                review = source.review(image_id, selected) if asset in ('review', 'overlay.png') else None
            if asset == 'predictions':
                return self.reply(200, result, frame_id=image_id)
            if asset == 'review':
                return self.reply(200, review, frame_id=image_id)
            payload = overlay(rgb, result, review) if asset == 'overlay.png' else png_bytes(Image.fromarray(rgb))
            return self.reply(200, payload, 'image/png', frame_id=image_id)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except PermissionError as exc:
            self.reply(403, {'error': str(exc)})
        except KeyError:
            self.reply(404, {'error': 'Unknown image ID'})
        except ValueError as exc:
            self.reply(400, {'error': str(exc)})
        except Exception:
            logging.exception('Image inference or export failed')
            self.reply(500, {'error': 'Image inference or export failed. See the local console.'})

    def do_POST(self):
        self.reply(405, {'error': 'The image directory server exposes read-only routes'})


def make_server(port, source):
    http = ThreadingHTTPServer(('127.0.0.1', port), ImageHandler)
    http.source = source
    return http


def serve(port, source):
    with make_server(port, source) as http:
        print(f'V5 Image Directory: http://127.0.0.1:{http.server_port}/', flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
