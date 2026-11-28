"""The window's local server, exercised over real HTTP."""

from __future__ import annotations

import base64
import http.client
import io
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from universalconvert import convert, neural, raster_io, settings as uc_settings
from universalconvert.app import server as srv
from universalconvert.settings import EngraveSettings

STATIC = Path(srv.STATIC_DIR)
LASER_TARGETS_IN_ORDER = ["laser:sketch", "laser:clean", "laser:tone", "laser:hatch", "laser:lines", "laser:regions", "laser:outline"]
NEURAL_MODELS = Path(r"L:\_scratch\greylayers\models\all")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
class Client:
    def __init__(self, app: srv.AppServer):
        self.app = app
        self.base = f"http://127.0.0.1:{app.port}"

    def call(self, method, path, body=None, token="good", headers=None):
        hdrs = dict(headers or {})
        if token == "good":
            hdrs["X-UC-Token"] = self.app.token
        elif token is not None:
            hdrs["X-UC-Token"] = token
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw, status = resp.read(), resp.status
        except urllib.error.HTTPError as exc:
            raw, status = exc.read(), exc.code
        try:
            return status, json.loads(raw)
        except ValueError:
            return status, raw

    def get(self, path, **kw):
        return self.call("GET", path, **kw)

    def post(self, path, body=None, **kw):
        return self.call("POST", path, {} if body is None else body, **kw)

    def ok(self, method, path, body=None):
        status, data = self.call(method, path, body)
        assert status == 200, data
        return data

    def raw(self, path, host=None, method="GET"):
        conn = http.client.HTTPConnection("127.0.0.1", self.app.port, timeout=10)
        try:
            conn.putrequest(method, path, skip_host=True)
            conn.putheader("Host", host if host is not None else f"127.0.0.1:{self.app.port}")
            conn.endheaders()
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def wait(self, batch, timeout=90):
        end = time.time() + timeout
        while time.time() < end:
            status, data = self.get(f"/api/progress?batch={batch}")
            assert status == 200, data
            if data["finished"]:
                return data
            time.sleep(0.1)
        raise AssertionError("the batch did not finish")


@pytest.fixture
def app(tmp_path):
    server = srv.AppServer(port=0, home=tmp_path / "home").start()
    yield server
    server.stop()


@pytest.fixture
def client(app):
    return Client(app)


@pytest.fixture(scope="module")
def photo():
    from skimage import data

    return Image.fromarray(data.astronaut()).resize((600, 400), Image.Resampling.LANCZOS)


@pytest.fixture
def samples(tmp_path, photo):
    """A folder of real files: JPEG, PNG, two-page PDF, SVG, DXF, and a .txt."""
    import ezdxf

    root = tmp_path / "samples"
    root.mkdir()
    photo.save(root / "photo.jpg", quality=92)
    photo.resize((300, 200)).save(root / "small.png")
    pages = [Image.new("RGB", (850, 1100), (250, 250, 250)), Image.new("RGB", (850, 1100), (200, 220, 240))]
    raster_io.images_to_pdf(pages, root / "scan.pdf", dpi=100)
    (root / "logo.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="50mm" viewBox="0 0 100 50">'
        '<rect x="10" y="10" width="80" height="30" fill="black"/></svg>',
        encoding="utf-8",
    )
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4
    doc.modelspace().add_lwpolyline([(0, 0), (120, 0), (120, 80), (0, 80)], close=True)
    doc.saveas(root / "part.dxf")
    (root / "notes.txt").write_text("hello", encoding="utf-8")
    return root


def png_info(data_url: str):
    assert data_url.startswith("data:image/png;base64,")
    img = Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1])))
    img.load()
    return img


def tone_dict() -> dict:
    """Default settings in tone mode: the default style is now clean lines,
    which needs the line and subject finders; these tests are about the window."""
    s = EngraveSettings().to_dict()
    s["mode"] = "tone"
    return s


# --------------------------------------------------------------------------
# security and static files
# --------------------------------------------------------------------------
def test_api_needs_the_token(client):
    for path in ("/api/state", "/api/prefs", "/api/progress?batch=x"):
        assert client.get(path, token=None)[0] == 403
        assert client.get(path, token="nope")[0] == 403
    status, data = client.post("/api/describe", {"paths": []}, token=None)
    assert status == 403 and "error" in data
    assert client.post("/api/describe", {"paths": []}, token="wrong")[0] == 403
    assert client.get("/api/state")[0] == 200


def test_unknown_host_is_refused(client):
    for host in ("evil.example", "127.0.0.1", "127.0.0.1:1", "localhost"):
        assert client.raw("/", host=host)[0] == 403
        status, _ = client.raw("/api/state", host=host)
        assert status == 403
    assert client.raw("/", host=f"localhost:{client.app.port}")[0] == 200
    assert client.raw("/", host=f"127.0.0.1:{client.app.port}")[0] == 200


def test_server_listens_on_loopback_only(app):
    assert app.httpd.server_address[0] == "127.0.0.1"
    with pytest.raises(ValueError):
        srv.AppServer(host="0.0.0.0", home=Path("."))


def test_index_carries_the_token_and_references_real_files(client):
    status, body = client.raw("/")
    assert status == 200
    html = body.decode("utf-8")
    assert client.app.token in html
    assert "{{TOKEN}}" not in html
    refs = re.findall(r'(?:src|href)="([^"#]+)"', html)
    assert refs, "index.html references nothing"
    for ref in refs:
        assert not re.match(r"^[a-z]+:", ref) and not ref.startswith("//"), f"external reference {ref}"
        assert (STATIC / ref).is_file(), ref
        assert client.raw("/" + ref)[0] == 200
    # the token never appears in a static file other than the page itself
    assert client.app.token.encode() not in client.raw("/app.js")[1]


def test_static_types(client):
    assert client.raw("/app.css")[0] == 200
    conn = http.client.HTTPConnection("127.0.0.1", client.app.port, timeout=10)
    conn.request("GET", "/app.js")
    resp = conn.getresponse()
    resp.read()
    assert resp.getheader("Content-Type").startswith("text/javascript")
    conn.close()
    assert client.raw("/missing.js")[0] == 404


@pytest.mark.parametrize("path", [
    "/../server.py", "/%2e%2e/server.py", "/..%5cserver.py", "/..%2fserver.py",
    "/static/../../server.py", "/../../pyproject.toml", "/C:/Windows/win.ini", "/%00",
    "/.." , "/../shell.py",
])
def test_static_path_traversal_is_not_served(client, path):
    status, body = client.raw(path)
    assert status in (400, 404)
    assert b"class AppServer" not in body and b"pywebview" not in body


def test_static_server_needs_get(client):
    status, data = client.call("POST", "/app.js", {}, token="good")
    assert status == 405


# --------------------------------------------------------------------------
# state, prefs, pick, open
# --------------------------------------------------------------------------
def test_state(client):
    data = client.ok("GET", "/api/state")
    assert data["app"] == "UniversalConvert"
    assert data["version"]
    assert data["native"] is False
    assert data["prefs"]["units"] == "in"
    assert data["engrave_defaults"] == json.loads(json.dumps(EngraveSettings().to_dict()))
    assert data["targets"] == list(convert.TARGETS)


def test_prefs_round_trip(client, app):
    assert client.ok("GET", "/api/prefs") == {"units": "in", "out_dir": None, "overwrite": "rename", "engrave": None}
    settings = EngraveSettings()
    settings.tone.levels = 4
    settings.prep.width_mm = 50.0
    out = client.ok("POST", "/api/prefs", {
        "units": "mm", "out_dir": "C:/somewhere", "overwrite": "skip", "engrave": settings.to_dict(),
    })
    assert out["units"] == "mm" and out["overwrite"] == "skip" and out["out_dir"] == "C:/somewhere"
    again = client.ok("GET", "/api/prefs")
    assert again == out
    assert again["engrave"]["tone"]["levels"] == 4
    assert client.ok("GET", "/api/state")["prefs"] == out
    # stored in the folder given to the server, and read by a fresh one
    assert app.prefs.path.is_file() and "home" in str(app.prefs.path)
    assert srv.Prefs(app.prefs.path.parent).load() == out
    # a partial update keeps the rest
    client.ok("POST", "/api/prefs", {"units": "in"})
    assert client.ok("GET", "/api/prefs")["overwrite"] == "skip"
    # unknown keys are ignored
    client.ok("POST", "/api/prefs", {"colour": "red"})
    assert "colour" not in client.ok("GET", "/api/prefs")


def test_prefs_reject_bad_values(client):
    for body in ({"units": "furlongs"}, {"overwrite": "maybe"}, {"out_dir": 5}, {"engrave": {"mode": "spray"}},
                 {"engrave": {"tone": {"levels": 99}}}, {"engrave": "text"}):
        status, data = client.post("/api/prefs", body)
        assert status == 400 and data["error"], body
    assert client.ok("GET", "/api/prefs")["units"] == "in"


def test_damaged_prefs_file_gives_defaults(app, client):
    app.prefs.path.parent.mkdir(parents=True, exist_ok=True)
    app.prefs.path.write_text("{ not json", encoding="utf-8")
    assert client.ok("GET", "/api/prefs")["units"] == "in"


def test_prefs_home_follows_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("UNIVERSALCONVERT_HOME", str(tmp_path / "elsewhere"))
    assert srv.default_home() == tmp_path / "elsewhere"
    server = srv.AppServer(port=0)
    try:
        assert server.prefs.path == tmp_path / "elsewhere" / "prefs.json"
    finally:
        server.httpd.server_close()


def test_pick_without_and_with_dialogs(client, app):
    assert client.ok("POST", "/api/pick", {"kind": "files"}) == {"paths": [], "unavailable": True}
    assert client.post("/api/pick", {"kind": "nonsense"})[0] == 400
    app.set_native(lambda: ["C:/a.png", "C:/b.png"], lambda: ["C:/folder"])
    assert client.ok("GET", "/api/state")["native"] is True
    assert client.ok("POST", "/api/pick", {"kind": "files"}) == {"paths": ["C:/a.png", "C:/b.png"]}
    assert client.ok("POST", "/api/pick", {"kind": "folder"}) == {"paths": ["C:/folder"]}


def test_open_only_opens_folders(client, app, tmp_path):
    opened = []
    app.open_folder = opened.append
    afile = tmp_path / "a.txt"
    afile.write_text("x")
    for bad in (str(afile), str(tmp_path / "nope"), "", None):
        status, data = client.post("/api/open", {"path": bad})
        assert status == 400 and data["error"]
    assert opened == []
    assert client.ok("POST", "/api/open", {"path": str(tmp_path)}) == {"ok": True}
    assert opened == [str(tmp_path)]


def test_errors_are_plain_json(client):
    assert client.get("/api/nothing")[0] == 404
    status, data = client.get("/api/describe")
    assert status == 405 and "error" in data
    status, data = client.post("/api/describe", {"paths": "not a list"})
    assert status == 400 and "error" in data
    req = urllib.request.Request(client.base + "/api/describe", data=b"{broken", method="POST",
                                 headers={"X-UC-Token": client.app.token})
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req)
    assert err.value.code == 400 and "error" in json.loads(err.value.read())


# --------------------------------------------------------------------------
# describe
# --------------------------------------------------------------------------
def by_name(files):
    return {f["name"]: f for f in files}


def test_describe_a_folder_of_real_files(client, samples):
    files = by_name(client.ok("POST", "/api/describe", {"paths": [str(samples)]})["files"])
    assert set(files) == {"photo.jpg", "small.png", "scan.pdf", "logo.svg", "part.dxf"}  # .txt is not picked up from a folder

    photo = files["photo.jpg"]
    assert (photo["kind"], photo["format"], photo["detail"], photo["frames"]) == ("image", "JPEG", "600 x 400 px", 1)
    assert photo["error"] is None
    assert "jpeg" not in photo["targets"]
    assert "svg" not in photo["targets"] and "dxf" not in photo["targets"]
    assert photo["targets"][-7:] == LASER_TARGETS_IN_ORDER
    assert {"png", "webp", "pdf"} <= set(photo["targets"])

    assert files["small.png"]["detail"] == "300 x 200 px"
    assert "png" not in files["small.png"]["targets"] and "jpeg" in files["small.png"]["targets"]

    pdf = files["scan.pdf"]
    assert (pdf["kind"], pdf["format"], pdf["detail"], pdf["frames"]) == ("pdf", "PDF", "8.50 x 11.00 in, 2 pages", 2)
    assert pdf["targets"][-7:] == LASER_TARGETS_IN_ORDER
    assert "svg" not in pdf["targets"] and "pdf" not in pdf["targets"] and "png" in pdf["targets"]

    svg = files["logo.svg"]
    assert (svg["kind"], svg["detail"]) == ("svg", "3.94 x 1.97 in")
    assert "dxf" in svg["targets"] and "pdf" in svg["targets"] and not any(t.startswith("laser") for t in svg["targets"])

    dxf = files["part.dxf"]
    assert (dxf["kind"], dxf["format"], dxf["detail"]) == ("dxf", "DXF", "4.72 x 3.15 in")
    assert "svg" in dxf["targets"] and not any(t.startswith("laser") for t in dxf["targets"])


def test_describe_reports_unusable_files(client, samples, tmp_path):
    broken = samples / "broken.png"
    broken.write_bytes(b"this is not a png")
    empty = samples / "empty.jpg"
    empty.write_bytes(b"")
    result = by_name(client.ok("POST", "/api/describe", {"paths": [
        str(samples / "notes.txt"), str(broken), str(empty), str(tmp_path / "missing.png")]})["files"])
    assert set(result) == {"notes.txt", "broken.png", "empty.jpg", "missing.png"}
    for name, f in result.items():
        assert f["error"] and f["targets"] == [], name
        assert "Traceback" not in f["error"]
    assert result["notes.txt"]["kind"] is None
    assert ".txt" in result["notes.txt"]["error"]


def test_describe_units_and_recursion(client, samples):
    client.ok("POST", "/api/prefs", {"units": "mm"})
    files = by_name(client.ok("POST", "/api/describe", {"paths": [str(samples / "scan.pdf"), str(samples / "part.dxf")]})["files"])
    assert files["scan.pdf"]["detail"] == "215.9 x 279.4 mm, 2 pages"
    assert files["part.dxf"]["detail"] == "120.0 x 80.0 mm"
    client.ok("POST", "/api/prefs", {"units": "in"})
    inner = samples / "inner"
    inner.mkdir()
    Image.new("RGB", (10, 10)).save(inner / "deep.png")
    flat = client.ok("POST", "/api/describe", {"paths": [str(samples)]})["files"]
    deep = client.ok("POST", "/api/describe", {"paths": [str(samples)], "recursive": True})["files"]
    assert "deep.png" not in by_name(flat) and "deep.png" in by_name(deep)
    twice = client.ok("POST", "/api/describe", {"paths": [str(samples / "photo.jpg"), str(samples / "photo.jpg")]})["files"]
    assert len(twice) == 1


def test_describe_multi_picture_gif(client, tmp_path):
    frames = [Image.new("RGB", (20, 10), c) for c in ((255, 0, 0), (0, 255, 0), (0, 0, 255))]
    path = tmp_path / "anim.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:])
    f = client.ok("POST", "/api/describe", {"paths": [str(path)]})["files"][0]
    assert f["frames"] == 3 and f["detail"] == "20 x 10 px, 3 pictures"


# --------------------------------------------------------------------------
# convert
# --------------------------------------------------------------------------
FAST_ENGRAVE = {
    "prep": {"width_mm": 30.0},
    "tone": {"levels": 3, "resolution": 6.0},
    "export": {"formats": ["svg"], "sidecar": True},
}


def test_convert_batch_with_every_outcome(client, samples, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "small.jpg").write_bytes(b"already here")           # makes the next job a skip
    broken = samples / "broken.png"
    broken.write_bytes(b"this is not a png")
    jobs = [
        {"path": str(samples / "photo.jpg"), "target": "png"},
        {"path": str(samples / "photo.jpg"), "target": "laser:tone", "engrave": FAST_ENGRAVE},
        {"path": str(broken), "target": "jpeg"},
        {"path": str(samples / "small.png"), "target": "jpeg", "options": {"overwrite": "skip"}},
        {"path": str(samples / "scan.pdf"), "target": "png", "options": {"dpi": 50, "frames": "all"}},
        {"path": str(samples / "logo.svg"), "target": "dxf"},
        {"path": str(samples / "photo.jpg"), "target": "laser:hatch", "frame": 0,
         "engrave": {"prep": {"width_mm": 25.0}, "hatch": {"levels": 3, "resolution": 6.0}}},
    ]
    batch = client.ok("POST", "/api/convert", {"jobs": jobs, "out_dir": str(out)})["batch"]
    result = client.wait(batch)
    assert result["total"] == 7 and result["done"] == 7 and result["finished"] and not result["cancelled"]
    items = result["items"]
    assert [i["status"] for i in items] == ["done", "done", "error", "skipped", "done", "done", "done"]

    png = Path(items[0]["outputs"][0])
    assert png.parent == out and png.name == "photo.png"
    assert Image.open(png).size == (600, 400)

    laser = [Path(p) for p in items[1]["outputs"]]
    names = sorted(p.name for p in laser)
    assert "photo.svg" in "".join(names) or any(n.endswith(".svg") for n in names)
    assert any(n.endswith(".layers.txt") for n in names)
    assert all(p.is_file() and p.stat().st_size > 0 for p in laser)

    assert items[2]["error"] and "Traceback" not in items[2]["error"] and items[2]["outputs"] == []
    assert items[3]["outputs"] == [] and items[3]["error"] is None
    assert (out / "small.jpg").read_bytes() == b"already here"

    pages = sorted(Path(p) for p in items[4]["outputs"])
    assert [p.name for p in pages] == ["scan-001.png", "scan-002.png"]
    assert Image.open(pages[0]).size == (425, 550)          # 8.5 x 11 in at 50 dpi

    assert Path(items[5]["outputs"][0]).suffix == ".dxf"
    assert Path(items[6]["outputs"][0]).is_file()


def test_convert_saves_beside_the_file_by_default(client, samples):
    batch = client.ok("POST", "/api/convert", {"jobs": [{"path": str(samples / "small.png"), "target": "bmp"}]})["batch"]
    item = client.wait(batch)["items"][0]
    assert item["status"] == "done"
    assert Path(item["outputs"][0]) == samples / "small.bmp"


def test_convert_options_reach_the_engine(client, samples, tmp_path):
    out = tmp_path / "opts"
    jobs = [{"path": str(samples / "photo.jpg"), "target": "png",
             "options": {"max_width_px": 100, "grey": True}}]
    item = client.wait(client.ok("POST", "/api/convert", {"jobs": jobs, "out_dir": str(out)})["batch"])["items"][0]
    img = Image.open(item["outputs"][0])
    assert img.size == (100, 67) and img.mode == "L"


def test_convert_default_overwrite_follows_prefs(client, samples, tmp_path):
    out = tmp_path / "again"
    jobs = [{"path": str(samples / "small.png"), "target": "bmp"}]
    client.ok("POST", "/api/prefs", {"overwrite": "skip"})
    for expected in ("done", "skipped"):
        item = client.wait(client.ok("POST", "/api/convert", {"jobs": jobs, "out_dir": str(out)})["batch"])["items"][0]
        assert item["status"] == expected


def test_convert_rejects_bad_requests(client, samples):
    photo = str(samples / "photo.jpg")
    bad = [
        {"jobs": []},
        {"jobs": "no"},
        {"jobs": [{"path": photo}]},
        {"jobs": [{"path": photo, "target": "docx"}]},
        {"jobs": [{"path": photo, "target": "laser:fire"}]},
        {"jobs": [{"path": photo, "target": "png", "options": {"quality": 500}}]},
        {"jobs": [{"path": photo, "target": "png", "options": {"dpi": "lots"}}]},
        {"jobs": [{"path": photo, "target": "png", "options": {"frames": "some"}}]},
        {"jobs": [{"path": photo, "target": "laser:tone", "engrave": {"tone": {"levels": 40}}}]},
        {"jobs": [{"path": photo, "target": "png"}], "out_dir": 7},
    ]
    for body in bad:
        status, data = client.post("/api/convert", body)
        assert status == 400 and data["error"], body


def test_empty_output_formats_are_refused_up_front(client, samples, tmp_path):
    jobs = [
        {"path": str(samples / "photo.jpg"), "target": "laser:tone", "engrave": {"export": {"formats": []}}},
        {"path": str(samples / "small.png"), "target": "bmp"},
    ]
    # An empty list of formats is refused before anything runs.
    status, data = client.post("/api/convert", {"jobs": jobs, "out_dir": str(tmp_path)})
    assert status == 400 and "formats" in data["error"]


def test_cancel_stops_before_the_next_job(client, samples, tmp_path):
    slow = {"prep": {"width_mm": 120.0}, "tone": {"levels": 8, "resolution": 12.0}, "export": {"formats": ["svg"]}}
    jobs = [{"path": str(samples / "photo.jpg"), "target": "laser:tone", "engrave": slow} for _ in range(6)]
    batch = client.ok("POST", "/api/convert", {"jobs": jobs, "out_dir": str(tmp_path / "c")})["batch"]
    assert client.ok("POST", "/api/cancel", {"batch": batch}) == {"ok": True}
    result = client.wait(batch)
    assert result["cancelled"] and result["finished"]
    statuses = [i["status"] for i in result["items"]]
    assert statuses.count("skipped") >= 1
    assert "queued" not in statuses and "working" not in statuses
    skipped = [i for i in result["items"] if i["status"] == "skipped"]
    assert skipped[0]["warnings"]
    assert result["done"] == result["total"]
    assert client.post("/api/cancel", {"batch": "nonsense"})[0] == 404
    assert client.get("/api/progress?batch=nonsense")[0] == 404


# --------------------------------------------------------------------------
# engraving preview
# --------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["tone", "hatch", "outline"])
@pytest.mark.parametrize("view", ["result", "colors", "original"])
def test_preview_every_mode_and_view(client, samples, mode, view):
    settings = EngraveSettings().to_dict()
    settings["mode"] = mode
    settings["prep"]["width_mm"] = 60.0
    settings["tone"]["levels"] = 4
    settings["hatch"]["levels"] = 4
    data = client.ok("POST", "/api/engrave/preview", {
        "path": str(samples / "photo.jpg"), "frame": 0, "settings": settings, "view": view, "max_px": 500})
    img = png_info(data["image"])
    assert max(img.size) <= 505 and max(img.size) >= 480
    assert abs(img.width / img.height - 1.5) < 0.02
    assert abs(data["width_mm"] / data["height_mm"] - 1.5) < 0.02
    assert abs(data["width_mm"] - 60.0) < 1e-6
    assert data["seconds"] >= 0
    if view == "original":
        assert data["layers"] == []
        assert img.mode == "L"
    else:
        assert data["layers"]
        for layer in data["layers"]:
            assert re.fullmatch(r"#[0-9a-f]{6}", layer["color"])
            assert layer["mode"] in ("fill", "line") and layer["nodes"] >= 0 and layer["name"]
        if mode == "outline":
            assert len(data["layers"]) == 1 and data["layers"][0]["dark"] is None
        else:
            assert len(data["layers"]) <= 3
            assert all(isinstance(l["dark"], int) for l in data["layers"])
        assert img.mode == ("RGB" if view == "colors" else "L")
        assert img.convert("L").getextrema()[0] < 255   # something was drawn


def test_preview_layer_colours_match_the_layer_list(client, samples):
    settings = tone_dict()
    settings["prep"]["width_mm"] = 40.0
    data = client.ok("POST", "/api/engrave/preview", {
        "path": str(samples / "photo.jpg"), "settings": settings, "view": "colors", "max_px": 400})
    img = png_info(data["image"]).convert("RGB")
    colours = {"#{:02x}{:02x}{:02x}".format(*rgb) for _n, rgb in img.getcolors(1 << 20)}
    assert {l["color"] for l in data["layers"]} <= colours | {"#000000"}


def test_preview_is_drawn_at_the_size_asked_for_and_sizes_follow_height(client, samples):
    settings = tone_dict()
    settings["prep"]["height_mm"] = 20.0
    settings["tone"]["resolution"] = 2.0
    coarse = client.ok("POST", "/api/engrave/preview", {
        "path": str(samples / "photo.jpg"), "settings": settings, "view": "result", "max_px": 900})
    assert abs(coarse["height_mm"] - 20.0) < 1e-6 and abs(coarse["width_mm"] - 30.0) < 1e-6
    img = png_info(coarse["image"])
    # a drawing is shapes: it is traced at the style's 2 px per mm but drawn as large as asked
    assert 890 <= img.width <= 900 and 590 <= img.height <= 600
    settings["tone"]["resolution"] = 10.0
    fine = client.ok("POST", "/api/engrave/preview", {
        "path": str(samples / "photo.jpg"), "settings": settings, "view": "result", "max_px": 900})
    # tracing at 2 px per mm really was coarser: far fewer points in the drawing
    assert sum(l["nodes"] for l in coarse["layers"]) < 0.5 * sum(l["nodes"] for l in fine["layers"])
    # zoomed in, the same drawing comes back larger, and so does the original
    for view in ("result", "original"):
        big = png_info(client.ok("POST", "/api/engrave/preview", {
            "path": str(samples / "photo.jpg"), "settings": settings, "view": view, "max_px": 2000})["image"])
        assert 1990 <= big.width <= 2000, view


def test_preview_reports_bad_settings_in_plain_words(client, samples):
    path = str(samples / "photo.jpg")
    for settings, word in (
        ({"tone": {"levels": 99}}, "levels"),
        ({"mode": "spray"}, "mode"),
        ({"prep": {"brightness": 7}}, "brightness"),
        ({"nonsense": 1}, "nonsense"),
    ):
        status, data = client.post("/api/engrave/preview", {"path": path, "settings": settings})
        assert status == 400 and word in data["error"], (settings, data)
        assert "Traceback" not in data["error"]
    status, data = client.post("/api/engrave/preview", {"path": path, "settings": EngraveSettings().to_dict(), "view": "sideways"})
    assert status == 400 and data["error"]
    status, data = client.post("/api/engrave/preview", {"path": str(samples / "gone.jpg"), "settings": EngraveSettings().to_dict()})
    assert status == 400 and data["error"]
    status, data = client.post("/api/engrave/preview", {"settings": EngraveSettings().to_dict()})
    assert status == 400


def test_preview_caches_the_decoded_picture(client, app, samples, monkeypatch):
    calls = []
    real = raster_io.load_image

    def counting(*a, **kw):
        calls.append(a)
        return real(*a, **kw)

    monkeypatch.setattr(raster_io, "load_image", counting)
    path = samples / "photo.jpg"
    for width in (30.0, 40.0, 50.0):
        s = tone_dict()
        s["prep"]["width_mm"] = width
        client.ok("POST", "/api/engrave/preview", {"path": str(path), "settings": s, "max_px": 300})
    assert len(calls) == 1
    path.write_bytes(path.read_bytes() + b"\x00")          # changed file: decoded again
    time.sleep(0.01)
    client.ok("POST", "/api/engrave/preview", {"path": str(path), "settings": tone_dict(), "max_px": 300})
    assert len(calls) == 2


def test_preview_of_a_pdf_page(client, samples):
    s = tone_dict()
    s["prep"]["width_mm"] = 50.0
    data = client.ok("POST", "/api/engrave/preview", {"path": str(samples / "scan.pdf"), "frame": 1, "settings": s, "max_px": 300})
    assert abs(data["width_mm"] / data["height_mm"] - 8.5 / 11) < 0.01
    status, err = client.post("/api/engrave/preview", {"path": str(samples / "scan.pdf"), "frame": 5, "settings": s})
    assert status == 400 and err["error"]


def test_preview_does_not_change_the_callers_settings(client, samples):
    s = tone_dict()
    before = json.dumps(s, sort_keys=True)
    client.ok("POST", "/api/engrave/preview", {"path": str(samples / "photo.jpg"), "settings": s, "max_px": 200})
    assert json.dumps(s, sort_keys=True) == before


# --------------------------------------------------------------------------
# line drawings and flat regions
# --------------------------------------------------------------------------
LINES_FAST = {
    "prep": {"width_mm": 40.0},
    "lines": {"engine": "classic", "resolution": 6.0, "two_layers": True},
    "export": {"formats": ["svg"], "sidecar": True},
}
REGIONS_FAST = {
    "prep": {"width_mm": 30.0},
    "regions": {"levels": 4, "resolution": 6.0, "region_mm": 2.0},
    "export": {"formats": ["svg"], "sidecar": True},
}


def svg_layers(path: Path) -> tuple[float, float, int]:
    """Page size in mm and the number of layer groups, read back from a file."""
    from universalconvert.importers.svg_in import read_svg

    text = path.read_text(encoding="utf-8")
    groups = len(re.findall(r'<g id="layer-\d+"', text))
    doc = read_svg(path)
    return doc.width_mm, doc.height_mm, groups


def settings_for(mode, **parts):
    s = EngraveSettings().to_dict()
    s["mode"] = mode
    s["prep"]["width_mm"] = 40.0
    s["lines"].update(engine="classic")
    for name, values in parts.items():
        s[name].update(values)
    return s


@pytest.fixture
def neural_models(monkeypatch):
    if not (NEURAL_MODELS / neural.MODEL_FILE).is_file():
        pytest.skip(f"the neural model {neural.MODEL_FILE} is not in {NEURAL_MODELS}")
    monkeypatch.setenv(neural.MODELS_ENV, str(NEURAL_MODELS))
    if not neural.available():
        pytest.skip("onnxruntime is not installed, so the neural edge finder cannot run")


def test_every_engraving_style_is_a_laser_target():
    assert list(srv.LASER_TARGETS) == LASER_TARGETS_IN_ORDER
    assert {t.split(":", 1)[1] for t in srv.LASER_TARGETS} == set(uc_settings.MODES)


def test_convert_batch_with_line_drawing_and_flat_regions(client, samples, tmp_path):
    out = tmp_path / "laser"
    jobs = [
        {"path": str(samples / "photo.jpg"), "target": "laser:lines", "engrave": LINES_FAST},
        {"path": str(samples / "photo.jpg"), "target": "laser:regions", "engrave": REGIONS_FAST},
    ]
    result = client.wait(client.ok("POST", "/api/convert", {"jobs": jobs, "out_dir": str(out)})["batch"])
    lines, regions = result["items"]
    assert lines["status"] == "done" and regions["status"] == "done", result

    svg = next(Path(p) for p in lines["outputs"] if p.endswith(".svg"))
    w, h, n = svg_layers(svg)
    assert abs(w - 40.0) < 0.01 and abs(h - 40.0 * 400 / 600) < 0.05
    assert n == 2                                       # strong and fine lines
    assert lines["warnings"] == []                      # classic was asked for, nothing to apologise for
    assert "Lines, bold" in svg.read_text(encoding="utf-8")

    svg = next(Path(p) for p in regions["outputs"] if p.endswith(".svg"))
    w, h, n = svg_layers(svg)
    assert abs(w - 30.0) < 0.01 and abs(h - 20.0) < 0.05
    assert 2 <= n <= 3                                  # 4 greys = 3 engraved bands, a band may come out empty
    sheet = next(Path(p) for p in regions["outputs"] if p.endswith(".txt")).read_text(encoding="utf-8")
    assert f"Layers: {n}" in sheet


def test_lines_with_one_layer_and_solid_shadows(client, samples, tmp_path):
    engrave = {"prep": {"width_mm": 40.0}, "export": {"formats": ["svg"], "sidecar": False},
               "lines": {"engine": "classic", "resolution": 6.0, "two_layers": False, "shadows": 0.3}}
    jobs = [{"path": str(samples / "photo.jpg"), "target": "laser:lines", "engrave": engrave}]
    item = client.wait(client.ok("POST", "/api/convert", {"jobs": jobs, "out_dir": str(tmp_path / "one")})["batch"])["items"][0]
    assert item["status"] == "done"
    assert svg_layers(Path(item["outputs"][0]))[2] == 2     # solid shadows + one line layer


def test_convert_names_a_fallback_from_the_neural_finder(client, samples, tmp_path, monkeypatch):
    monkeypatch.setattr(neural, "model_path", lambda: None)
    engrave = {"prep": {"width_mm": 30.0}, "export": {"formats": ["svg"]},
               "lines": {"engine": "neural", "resolution": 6.0}}
    jobs = [{"path": str(samples / "photo.jpg"), "target": "laser:lines", "engrave": engrave}]
    item = client.wait(client.ok("POST", "/api/convert", {"jobs": jobs, "out_dir": str(tmp_path / "fb")})["batch"])["items"][0]
    assert item["status"] == "done"
    assert item["warnings"] and "classic" in item["warnings"][0].lower()


def test_convert_refuses_bad_line_and_region_settings(client, samples):
    photo = str(samples / "photo.jpg")
    for target, engrave, word in (
        ("laser:lines", {"lines": {"detail": 3}}, "detail"),
        ("laser:lines", {"lines": {"engine": "quantum"}}, "engine"),
        ("laser:lines", {"lines": {"shadows": 1}}, "shadows"),
        ("laser:regions", {"regions": {"merge": 5}}, "merge"),
        ("laser:regions", {"regions": {"region_mm": 0}}, "region_mm"),
        ("laser:tone", {"tone": {"thresholds": "wild"}}, "thresholds"),
    ):
        status, data = client.post("/api/convert", {"jobs": [{"path": photo, "target": target, "engrave": engrave}]})
        assert status == 400 and word in data["error"], (engrave, data)


@pytest.mark.parametrize("mode", uc_settings.MODES)
def test_preview_accepts_every_mode_there_is(client, samples, mode):
    data = client.ok("POST", "/api/engrave/preview", {
        "path": str(samples / "photo.jpg"), "settings": settings_for(mode, tone={"levels": 3}, hatch={"levels": 3},
                                                                       regions={"levels": 3}), "max_px": 300})
    img = png_info(data["image"])
    assert abs(img.width / img.height - 1.5) < 0.03
    assert bool(data["layers"]) == (mode != "sketch")


def test_preview_of_a_line_drawing_shows_both_stroke_layers(client, samples):
    path = str(samples / "photo.jpg")
    s = settings_for("lines")
    result = client.ok("POST", "/api/engrave/preview", {"path": path, "settings": s, "view": "result", "max_px": 600})
    colors = client.ok("POST", "/api/engrave/preview", {"path": path, "settings": s, "view": "colors", "max_px": 600})
    for data in (result, colors):
        img = png_info(data["image"])
        assert max(img.size) <= 605 and abs(img.width / img.height - 1.5) < 0.02
        assert abs(data["width_mm"] / data["height_mm"] - 1.5) < 0.02
        assert [l["name"] for l in data["layers"]] == ["Lines, fine", "Lines, bold"]
        assert all(l["mode"] == "line" and l["dark"] is None and l["nodes"] > 0 for l in data["layers"])
        assert data["engine"] == "classic" and data["engine_note"] is None and data["device"] is None
    grey = png_info(result["image"])
    assert grey.mode == "L" and grey.getextrema()[0] < 60       # lines are dark enough to read
    ink = int((np.asarray(grey) < 128).sum())
    assert ink > 0.01 * grey.width * grey.height               # and thick enough to see at this size

    rgb = png_info(colors["image"]).convert("RGB")
    seen = {"#{:02x}{:02x}{:02x}".format(*c) for _n, c in rgb.getcolors(1 << 20)}
    fine, bold = (l["color"] for l in colors["layers"])
    assert fine != bold
    assert fine in seen and bold in seen, (fine, bold)


def test_preview_of_a_line_drawing_with_shadows_and_one_layer(client, samples):
    s = settings_for("lines", lines={"two_layers": False, "shadows": 0.35})
    data = client.ok("POST", "/api/engrave/preview", {"path": str(samples / "photo.jpg"), "settings": s,
                                                       "view": "colors", "max_px": 400})
    assert [l["name"] for l in data["layers"]][-1] == "Lines"
    assert len(data["layers"]) == 2 and data["layers"][0]["mode"] == "fill"


def test_preview_of_flat_regions(client, samples):
    s = settings_for("regions", regions={"levels": 4, "region_mm": 2.0, "merge": 0.6})
    for view in ("result", "colors"):
        data = client.ok("POST", "/api/engrave/preview", {"path": str(samples / "photo.jpg"), "settings": s,
                                                           "view": view, "max_px": 400})
        img = png_info(data["image"])
        assert abs(img.width / img.height - 1.5) < 0.03
        assert 2 <= len(data["layers"]) <= 3
        assert all(l["mode"] == "fill" and isinstance(l["dark"], int) for l in data["layers"])
        assert data["engine"] is None and data["engine_note"] is None
    assert data["width_mm"] == pytest.approx(40.0)


def test_preview_says_why_the_neural_finder_was_not_used(client, samples, monkeypatch):
    monkeypatch.setattr(neural, "model_path", lambda: None)
    s = settings_for("lines", lines={"engine": "neural"})
    data = client.ok("POST", "/api/engrave/preview", {"path": str(samples / "photo.jpg"), "settings": s, "max_px": 300})
    assert data["engine"] == "classic"
    assert data["engine_note"] and "classic" in data["engine_note"].lower()
    assert data["layers"]


def test_preview_with_the_neural_finder(client, samples, neural_models):
    s = settings_for("lines", lines={"engine": "neural", "quality": "fast"})
    data = client.ok("POST", "/api/engrave/preview", {"path": str(samples / "photo.jpg"), "settings": s,
                                                       "view": "colors", "max_px": 500})
    img = png_info(data["image"])
    assert abs(img.width / img.height - 1.5) < 0.02
    assert data["engine"] == "neural" and data["engine_note"] is None
    assert data["device"] in ("graphics card", "processor")
    assert [l["name"] for l in data["layers"]] == ["Lines, fine", "Lines, bold"]
    # once it has run, the state knows what it ran on
    assert client.ok("GET", "/api/state")["neural"] == {"available": True, "device": data["device"], "reason": None}


def test_state_reports_the_neural_finder(client, monkeypatch):
    monkeypatch.setattr(srv, "_neural_device", None)
    monkeypatch.setattr(neural, "available", lambda: False)
    monkeypatch.setattr(neural, "unavailable_reason", lambda: "The model file was not found.")
    assert client.ok("GET", "/api/state")["neural"] == {
        "available": False, "device": None, "reason": "The model file was not found."}

    def loaded():
        raise AssertionError("asking for the state must not load the network")

    monkeypatch.setattr(neural, "available", lambda: True)
    monkeypatch.setattr(neural, "unavailable_reason", lambda: None)
    monkeypatch.setattr(neural, "device", loaded)
    assert client.ok("GET", "/api/state")["neural"] == {"available": True, "device": None, "reason": None}
    monkeypatch.setattr(srv, "_neural_device", "graphics card")
    assert client.ok("GET", "/api/state")["neural"]["device"] == "graphics card"


def test_state_neural_block_matches_the_engine(client, monkeypatch):
    monkeypatch.setattr(srv, "_neural_device", None)
    block = client.ok("GET", "/api/state")["neural"]
    assert set(block) == {"available", "device", "reason"}
    assert block["available"] is neural.available()
    assert (block["reason"] is None) == block["available"]
    assert block["device"] is None


def test_a_slow_preview_does_not_block_other_requests(client, samples, monkeypatch):
    import threading

    from universalconvert import pipeline

    real = pipeline.engrave
    started = threading.Event()

    def slow(*a, **kw):
        started.set()
        time.sleep(2.0)
        return real(*a, **kw)

    monkeypatch.setattr(pipeline, "engrave", slow)
    box = {}

    def run():
        box["r"] = client.post("/api/engrave/preview", {"path": str(samples / "photo.jpg"),
                                                         "settings": settings_for("lines"), "max_px": 200})

    worker = threading.Thread(target=run)
    worker.start()
    assert started.wait(10)
    began = time.perf_counter()
    assert client.ok("GET", "/api/state")["app"] == "UniversalConvert"
    assert client.ok("POST", "/api/describe", {"paths": [str(samples / "small.png")]})["files"][0]["error"] is None
    assert client.ok("GET", "/api/prefs")["units"] == "in"
    assert time.perf_counter() - began < 1.5, "other requests waited for the preview"
    worker.join(30)
    assert box["r"][0] == 200


def test_preview_reports_bad_line_and_region_settings_in_plain_words(client, samples):
    path = str(samples / "photo.jpg")
    for settings, word in (
        ({"lines": {"detail": 2}}, "detail"),
        ({"lines": {"engine": "magic"}}, "engine"),
        ({"regions": {"merge": -1}}, "merge"),
        ({"regions": {"region_mm": 500}}, "region_mm"),
        ({"prep": {"local_contrast": 4}}, "local_contrast"),
        ({"tone": {"smoothing": "smudge"}}, "smoothing"),
        ({"hatch": {"min_feature_mm": -1}}, "min_feature_mm"),
    ):
        status, data = client.post("/api/engrave/preview", {"path": path, "settings": {"mode": "lines", **settings}})
        assert status == 400 and word in data["error"], (settings, data)
        assert "Traceback" not in data["error"]


def test_photo_quality_options_reach_the_engine(client, samples):
    """Each of the new tone, hatch and regions options changes the picture."""
    path = str(samples / "photo.jpg")

    def layers(mode, **parts):
        merged = {"tone": {"levels": 4}, "hatch": {"levels": 4}, "regions": {"levels": 4}}
        for name, values in parts.items():
            merged[name] = {**merged.get(name, {}), **values}
        s = settings_for(mode, **merged)
        data = client.ok("POST", "/api/engrave/preview", {"path": path, "settings": s, "view": "colors", "max_px": 400})
        return data["image"], [l["nodes"] for l in data["layers"]]

    for mode in ("tone", "hatch", "regions"):
        base = layers(mode)
        for part in (
            {mode: {"thresholds": "even"}}, {mode: {"thresholds": "balanced"}},
            {mode: {"smoothing": "blur" if mode != "hatch" else "edge"}}, {mode: {"min_feature_mm": 1.5}},
        ):
            assert layers(mode, **part) != base, (mode, part)
    assert layers("tone", prep={"local_contrast": 1.0}) != layers("tone")


def test_prefs_keep_the_new_settings(client):
    s = EngraveSettings()
    s.mode = "lines"
    s.lines.engine = "neural"
    s.lines.shadows = 0.2
    s.regions.merge = 0.9
    s.tone.thresholds = "balanced"
    s.prep.local_contrast = 0.5
    client.ok("POST", "/api/prefs", {"engrave": s.to_dict()})
    again = client.ok("GET", "/api/prefs")["engrave"]
    assert again["mode"] == "lines" and again["lines"]["engine"] == "neural" and again["regions"]["merge"] == 0.9
    assert again["tone"]["thresholds"] == "balanced" and again["prep"]["local_contrast"] == 0.5


# --------------------------------------------------------------------------
# the page itself
# --------------------------------------------------------------------------
def test_page_offers_every_new_control_with_a_label():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for text in ("Tone layers", "Hatch lines", "Line drawing", "Flat regions", "Outline",
                 "Grey steps", "Best fit for this picture", "Even steps", "Equal areas",
                 "Keep edges sharp", "Smallest detail", "Local contrast", "Patch size",
                 "Join similar patches", "Line finder", "Neural (follows object outlines)",
                 "Classic (edge detection)", "Strong and fine lines on separate layers", "Solid shadows"):
        assert text in html, text
    assert "Balance greys to this picture" not in html
    for target in ("Laser: tone layers", "Laser: hatch lines", "Laser: line drawing",
                   "Laser: flat regions", "Laser: outline"):
        assert f"'{target}'" in js, target
    # every label points at a real control, and every labelled group at a real label
    all_ids = re.findall(r'\bid="([^"]+)"', html)
    ids = set(all_ids)
    assert len(ids) == len(all_ids), "duplicate ids"
    for ref in re.findall(r'\bfor="([^"]+)"', html):
        assert ref in ids, ref
    for ref in re.findall(r'aria-labelledby="([^"]+)"', html):
        assert ref in ids, ref
    for m in ("tone", "hatch", "lines", "regions", "outline"):
        assert f'name="e-mode" value="{m}"' in html


# --------------------------------------------------------------------------
# zoom and pan of the preview
# --------------------------------------------------------------------------
def test_the_preview_has_zoom_buttons_and_a_focusable_stage():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    for label in ("Zoom out", "Fit to window", "Zoom in"):
        assert re.search(rf'<button[^>]*aria-label="{label}"', html), label
    assert html.index('aria-label="Zoom out"') < html.index('aria-label="Fit to window"') < html.index('aria-label="Zoom in"')
    assert html.index('id="e-toggle"') < html.index('aria-label="Zoom out"') < html.index('id="e-look"')
    assert re.search(r'<div[^>]*id="e-stage"[^>]*tabindex="0"', html)


def test_the_script_zooms_pans_and_asks_for_a_sharper_preview():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for event in ("'wheel'", "'pointerdown'", "'pointermove'", "'pointerup'", "'dblclick'", "'keydown'"):
        assert event in js, event
    for key in ("'+'", "'='", "'-'", "'0'", "'ArrowLeft'", "'ArrowRight'", "'ArrowUp'", "'ArrowDown'"):
        assert key in js, key
    assert "ZOOM_MIN = 1," in js and "ZOOM_MAX = 8," in js and "ZOOM_STEP = 1.25" in js
    assert "MAX_PREVIEW_PX = 4000" in js
    assert "Math.min(MAX_PREVIEW_PX," in js          # the larger-preview request is capped
    assert "devicePixelRatio" in js and "setPointerCapture" in js
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert not re.search(r'title="[^"]*(zoom|pan)', html, re.I)   # no tooltips made of prose


def test_a_larger_preview_can_be_asked_for(client, samples):
    settings = tone_dict()
    settings["prep"]["width_mm"] = 400.0
    settings["tone"]["resolution"] = 20.0
    path = str(samples / "photo.jpg")
    small = client.ok("POST", "/api/engrave/preview", {"path": path, "settings": settings, "view": "original", "max_px": 900})
    large = client.ok("POST", "/api/engrave/preview", {"path": path, "settings": settings, "view": "original", "max_px": 2000})
    assert max(png_info(small["image"]).size) <= 905
    assert 900 < max(png_info(large["image"]).size) <= 2005


# --------------------------------------------------------------------------
# lines around the grey areas
# --------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["tone", "hatch", "regions"])
def test_preview_shows_the_outlines_layer_and_draws_it(client, samples, mode):
    def preview(outline):
        settings = EngraveSettings().to_dict()
        settings["mode"] = mode
        settings["prep"]["width_mm"] = 60.0
        for key in ("tone", "hatch", "regions"):
            settings[key]["levels"] = 4
        settings[mode]["outline"] = outline
        return client.ok("POST", "/api/engrave/preview", {
            "path": str(samples / "photo.jpg"), "settings": settings, "view": "colors", "max_px": 500})

    off, on = preview(False), preview(True)
    assert [l["name"] for l in on["layers"][:-1]] == [l["name"] for l in off["layers"]]
    last = on["layers"][-1]
    assert last["name"] == "Outlines" and last["mode"] == "line" and last["nodes"] > 0
    assert last["color"] not in {l["color"] for l in on["layers"][:-1]}
    img = png_info(on["image"]).convert("RGB")
    colours = {"#{:02x}{:02x}{:02x}".format(*rgb) for _n, rgb in img.getcolors(1 << 20)}
    assert last["color"] in colours          # the lines are visible in the preview


def test_convert_batch_writes_the_outlines_layer_into_the_svg(client, samples, tmp_path):
    from universalconvert.importers.svg_in import read_svg

    out = tmp_path / "out"
    jobs = [{"path": str(samples / "photo.jpg"), "target": "laser:tone",
             "engrave": {"prep": {"width_mm": 30.0},
                         "tone": {"levels": 4, "resolution": 6.0, "outline": True}}}]
    item = client.wait(client.ok("POST", "/api/convert", {"jobs": jobs, "out_dir": str(out)})["batch"])["items"][0]
    assert item["status"] == "done", item
    doc = read_svg(out / "photo.svg")
    layers = doc.non_empty_layers()
    assert len(layers) == 4 and layers[-1].mode == "line"
    assert len({l.color for l in layers}) == 4
    sheet = (out / "photo.layers.txt").read_text(encoding="utf-8")
    assert "Outlines" in sheet


def test_the_window_offers_the_outline_checkbox_in_the_greys_group():
    static = Path(srv.__file__).parent / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    js = (static / "app.js").read_text(encoding="utf-8")
    grey_group = html.split('id="grp-bands"', 1)[1].split("</fieldset>", 1)[0]
    assert 'id="e-outline-regions"' in grey_group and "Draw lines around the grey areas" in grey_group
    assert "band.outline = $('#e-outline-regions').checked" in js
    assert "$('#e-outline-regions').checked = !!band.outline" in js


# --------------------------------------------------------------------------
# clean lines: the default style
# --------------------------------------------------------------------------
ALL_MODELS = Path(r"L:\_scratch\greylayers\models\all")


@pytest.fixture
def clean_models(monkeypatch):
    """The line finder and the subject finder, as the engine finds them."""
    from universalconvert import subject

    for name in (neural.MODEL_FILE, subject.MODEL_FILE):
        if not (ALL_MODELS / name).is_file():
            pytest.skip(f"the model {name} is not in {ALL_MODELS}")
    monkeypatch.setenv(neural.MODELS_ENV, str(ALL_MODELS))
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        pytest.skip("onnxruntime is not installed")


def clean_dict(width_mm=40.0, **clean) -> dict:
    s = EngraveSettings().to_dict()
    s["mode"] = "clean"
    s["prep"]["width_mm"] = width_mm
    s["clean"].update(clean)
    return s


@pytest.fixture
def dark_block(tmp_path):
    """A white page with one black rectangle: 200 x 120 of 600 x 400 pixels,
    so 10 % of the page is dark."""
    img = Image.new("RGB", (600, 400), (255, 255, 255))
    img.paste((0, 0, 0), (200, 140, 400, 260))
    path = tmp_path / "block.png"
    img.save(path)
    return path


def ink_fraction(data_url: str) -> float:
    grey = np.asarray(png_info(data_url).convert("L"))
    return float((grey < 128).mean())


def test_sketch_is_the_default_and_the_first_laser_choice(client):
    assert EngraveSettings().mode == "clean"
    assert srv.LASER_TARGETS[0] == "laser:sketch"
    assert list(srv.LASER_TARGETS) == LASER_TARGETS_IN_ORDER
    state = client.ok("GET", "/api/state")
    assert state["laser_modes"][0] == "sketch" and state["laser_modes"] == list(srv.LASER_MODES)
    assert state["default_laser_mode"] == "sketch" == uc_settings.DEFAULT_LASER_MODE


def test_sketch_job_writes_one_greyscale_png_at_ten_pixels_per_mm(client, samples, tmp_path):
    out = tmp_path / "sketch"
    jobs = [{"path": str(samples / "photo.jpg"), "target": "laser:sketch",
             "engrave": {"prep": {"width_mm": 40.0}}}]
    item = client.wait(client.ok("POST", "/api/convert", {"jobs": jobs, "out_dir": str(out)})["batch"])["items"][0]
    assert item["status"] == "done", item
    assert len(item["outputs"]) == 1 and item["outputs"][0].endswith(".png")
    from PIL import Image

    with Image.open(item["outputs"][0]) as im:
        assert im.mode == "L"
        w, h = im.size
    assert abs(w - 400) <= 1 and abs(h - 400 * 400 / 600) <= 1, (w, h)
    print("sketch png", w, h)


def test_sketch_preview_returns_a_picture_and_no_layers(client, samples):
    data = client.ok("POST", "/api/engrave/preview", {"path": str(samples / "photo.jpg"),
                     "settings": {"mode": "sketch", "prep": {"width_mm": 40.0}}, "max_px": 300})
    assert data["image"].startswith("data:image/png;base64,") and data["layers"] == []
    assert abs(data["width_mm"] - 40.0) < 0.01
    assert png_info(data["image"]).mode == "L"


def test_state_has_the_subject_block(client, monkeypatch):
    from universalconvert import subject

    monkeypatch.setattr(subject, "available", lambda: False)
    monkeypatch.setattr(subject, "unavailable_reason", lambda: "The subject model was not found.")
    assert client.ok("GET", "/api/state")["subject"] == {
        "available": False, "reason": "The subject model was not found."}
    monkeypatch.setattr(subject, "available", lambda: True)
    monkeypatch.setattr(subject, "unavailable_reason", lambda: None)
    assert client.ok("GET", "/api/state")["subject"] == {"available": True, "reason": None}

    def broken():
        raise RuntimeError("boom")

    monkeypatch.setattr(subject, "available", broken)       # a failing check must not break the page
    block = client.ok("GET", "/api/state")["subject"]
    assert block["available"] is False and block["reason"]


def test_state_subject_block_matches_the_finder(client, clean_models):
    from universalconvert import subject

    block = client.ok("GET", "/api/state")["subject"]
    assert set(block) == {"available", "reason"}
    assert block["available"] is True and subject.available() is True
    assert block["reason"] is None


def test_clean_settings_are_refused_in_plain_words(client, samples):
    photo = str(samples / "photo.jpg")
    for clean, word in (({"detail": 3}, "detail"), ({"merge_doubles_mm": -1}, "merge_doubles_mm"),
                        ({"straighten_mm": 99}, "straighten_mm"), ({"feature_darkness": 1.5}, "feature_darkness")):
        status, data = client.post("/api/convert", {"jobs": [{"path": photo, "target": "laser:clean", "engrave": {"clean": clean}}]})
        assert status == 400 and word in data["error"], (clean, data)
        status, data = client.post("/api/engrave/preview", {"path": photo, "settings": {"mode": "clean", "clean": clean}})
        assert status == 400 and word in data["error"], (clean, data)


def test_prefs_keep_the_clean_settings(client):
    s = EngraveSettings()
    s.clean.subject_only = False
    s.clean.detail = 0.0
    s.clean.fill_features = True
    s.clean.merge_doubles_mm = 0.0
    s.clean.straighten_mm = 0.0
    client.ok("POST", "/api/prefs", {"engrave": s.to_dict()})
    again = client.ok("GET", "/api/prefs")["engrave"]
    assert again["mode"] == "clean" and again["clean"] == s.to_dict()["clean"]
    assert client.post("/api/prefs", {"engrave": {"clean": {"detail": 2}}})[0] == 400


def test_clean_notes_come_from_the_engine_document():
    def doc(**meta):
        return type("Doc", (), {"meta": meta})()

    assert srv._doc_notes(doc(subject_note="No subject was found.", engine_note="Classic lines were used.")) == [
        "No subject was found.", "Classic lines were used."]
    assert srv._doc_notes(doc(subject_note="Same.", engine_note="Same.")) == ["Same."]
    assert srv._doc_notes(doc()) == []


def test_convert_batch_clean_lines_writes_an_svg_of_the_right_size(client, samples, tmp_path, clean_models):
    out = tmp_path / "clean"
    engrave = {"prep": {"width_mm": 50.0}, "clean": {"resolution": 6.0}, "export": {"formats": ["svg"], "sidecar": True}}
    jobs = [{"path": str(samples / "photo.jpg"), "target": "laser:clean", "engrave": engrave}]
    item = client.wait(client.ok("POST", "/api/convert", {"jobs": jobs, "out_dir": str(out)})["batch"])["items"][0]
    assert item["status"] == "done", item
    svg = next(Path(p) for p in item["outputs"] if p.endswith(".svg"))
    w, h, n = svg_layers(svg)
    assert abs(w - 50.0) < 0.01 and abs(h - 50.0 * 400 / 600) < 0.05
    assert 1 <= n <= 3                                     # main lines, features, outline
    sheet = next(Path(p) for p in item["outputs"] if p.endswith(".txt")).read_text(encoding="utf-8")
    assert f"Layers: {n}" in sheet


def test_clean_preview_of_a_real_photo(client, samples, clean_models):
    path = str(samples / "photo.jpg")
    s = clean_dict(width_mm=60.0)
    for view in ("result", "colors"):
        data = client.ok("POST", "/api/engrave/preview", {"path": path, "settings": s, "view": view, "max_px": 600})
        img = png_info(data["image"])
        assert max(img.size) <= 605 and abs(img.width / img.height - 1.5) < 0.02
        assert data["width_mm"] == pytest.approx(60.0) and abs(data["width_mm"] / data["height_mm"] - 1.5) < 0.02
        assert data["layers"] and all(l["mode"] in ("line", "fill") and l["nodes"] > 0 for l in data["layers"])
        assert {l["name"] for l in data["layers"]} <= {"Main lines", "Features", "Outline"}
        assert isinstance(data["notes"], list)
        assert img.mode == ("RGB" if view == "colors" else "L")
        ink = ink_fraction(data["image"])
        assert 0.002 < ink < 0.5, ink                        # drawn, and not a black page


def test_clean_preview_says_when_the_whole_picture_was_traced(client, samples, tmp_path, monkeypatch):
    from universalconvert import subject

    monkeypatch.setenv(neural.MODELS_ENV, str(tmp_path))     # no models at all
    assert not subject.available()
    s = clean_dict(width_mm=40.0, subject_only=True, detail=0.0)
    data = client.ok("POST", "/api/engrave/preview", {"path": str(samples / "photo.jpg"), "settings": s, "max_px": 300})
    assert data["notes"] and all(isinstance(n, str) and n for n in data["notes"])
    assert "Outline" not in [l["name"] for l in data["layers"]]    # the whole page has no outline
    jobs = [{"path": str(samples / "photo.jpg"), "target": "laser:clean",
             "engrave": {"prep": {"width_mm": 30.0}, "clean": {"detail": 0.0, "resolution": 6.0}, "export": {"formats": ["svg"]}}}]
    item = client.wait(client.ok("POST", "/api/convert", {"jobs": jobs, "out_dir": str(tmp_path / "o")})["batch"])["items"][0]
    assert item["status"] == "done" and item["warnings"]      # the same sentence reaches the file list


def test_clean_fill_features_draws_the_dark_block_solid(client, dark_block, monkeypatch, tmp_path):
    """Known answer: 10 % of the page is a black block. Filled, about a tenth
    of the preview is ink; outlined, only a thin ring of it is."""
    monkeypatch.setenv(neural.MODELS_ENV, str(tmp_path))     # whole page is the subject; no models needed

    def preview(**clean):
        s = clean_dict(width_mm=60.0, subject_only=False, detail=0.0, **clean)
        return client.ok("POST", "/api/engrave/preview", {"path": str(dark_block), "settings": s, "max_px": 600})

    filled = preview(fill_features=True)
    ringed = preview(fill_features=False)
    assert [l["mode"] for l in filled["layers"]] == ["fill"]
    assert [l["mode"] for l in ringed["layers"]] == ["line"]
    assert ink_fraction(filled["image"]) == pytest.approx(0.10, abs=0.03)
    assert 0.002 < ink_fraction(ringed["image"]) < 0.06


def test_clean_default_settings_preview_a_real_photo(client, samples, clean_models):
    """The window's first choice, with nothing changed, on a real photograph."""
    data = client.ok("POST", "/api/engrave/preview", {"path": str(samples / "photo.jpg"),
                                                       "settings": EngraveSettings().to_dict(), "max_px": 500})
    assert data["layers"] and abs(data["width_mm"] / data["height_mm"] - 1.5) < 0.02


def test_the_window_offers_the_clean_lines_controls():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    group = html.split('id="grp-clean"', 1)[1].split("</fieldset>", 1)[0]
    ordered = ["Subject only (leave out the background)", "Lines inside the subject", "Outline the subject",
               "Draw windows and other dark features", "Fill them in solid", "Merge doubled lines",
               "Straighten nearly straight lines"]
    positions = [group.index(t) for t in ordered]
    assert positions == sorted(positions), "controls are out of order"
    for control in ("e-subject", "e-cdetail", "e-coutline", "e-features", "e-fillfeat", "e-merge-doubles", "e-straighten"):
        assert f'id="{control}"' in group, control
    assert 'class="check indent"' in group and 'id="e-subject-reason"' in group
    assert 'min="0" max="100"' in group
    # Clean lines is the first style, and its radio comes before Tone layers
    assert html.index('name="e-mode" value="clean"') < html.index('name="e-mode" value="tone"')
    assert "Clean lines" in html
    assert js.index("'laser:clean': 'Laser: clean lines'") < js.index("'laser:tone'")
    # Sketch is first and the default; it hides every style group and the file choices
    assert html.index('name="e-mode" value="sketch"') < html.index('name="e-mode" value="clean"')
    assert "|| 'sketch'" in js and "'laser:sketch': 'Laser: sketch'" in js
    assert "$('#grp-files').hidden = sk" in js
    # a sketch has no layers, so the layers panel is taken away rather than explained
    assert 'id="eng-layers"' in html and "$('#eng-layers').hidden = sk" in js
    # the window carries no sentences explaining what its controls do
    for sentence in ("pencil-like", "One picture, no layers", "keeps its proportions", "Thinner marks", "Leave empty"):
        assert sentence not in html and sentence not in js, sentence
    # the picture controls that do not apply are hidden for this style, and the grey group is band-only
    assert "$('#grp-clean').hidden = m !== 'clean'" in js and "$('#row-localc').hidden = m === 'clean'" in js
    assert "BAND_MODES = ['tone', 'hatch', 'regions']" in js
    assert 'id="row-localc"' in html and 'id="row-detail"' in html
    # the settings reach the engine through the same object as every other style
    for field in ("subject_only", "detail", "outline", "features", "fill_features", "merge_doubles_mm", "straighten_mm"):
        assert f"cl.{field}" in js, field
    assert "S.subject" in js and "r.notes" in js


# --------------------------------------------------------------------------
# keeping the letters of a logo empty
# --------------------------------------------------------------------------
def _flat_logo(path: Path) -> Path:
    """A teal ring with an orange fill and a green square on white."""
    ys, xs = np.mgrid[0:200, 0:300]
    d = np.hypot(xs - 90, ys - 100)
    img = np.full((200, 300, 3), 255, dtype=np.uint8)
    img[d < 34] = (250, 190, 110)
    img[(d >= 36) & (d <= 50)] = (0, 128, 128)
    img[(xs >= 180) & (xs < 230) & (ys >= 60) & (ys < 110)] = (0, 160, 60)
    Image.fromarray(img).save(path)
    return path


def test_the_preview_says_whether_the_picture_was_traced_as_a_logo(client, samples, tmp_path):
    flat = _flat_logo(tmp_path / "flat.png")
    for picture, path, expected in (("auto", flat, True), ("auto", samples / "photo.jpg", False),
                                    ("photo", flat, False), ("logo", samples / "photo.jpg", True)):
        s = EngraveSettings().to_dict()
        s["mode"] = "tone"
        s["prep"]["width_mm"] = 40.0
        s["tone"].update(levels=4, picture=picture)
        data = client.ok("POST", "/api/engrave/preview", {"path": str(path), "settings": s, "max_px": 300})
        assert data["logo"] is expected, (picture, path.name)
    # the original view carries no verdict of its own
    s = EngraveSettings().to_dict()
    assert client.ok("POST", "/api/engrave/preview",
                     {"path": str(flat), "settings": s, "view": "original", "max_px": 200})["logo"] is False


def test_the_setting_changes_what_a_logo_preview_burns(client, tmp_path):
    flat = _flat_logo(tmp_path / "flat.png")
    sizes = {}
    for keep in (True, False):
        s = EngraveSettings().to_dict()
        s["mode"] = "tone"
        s["prep"]["width_mm"] = 40.0
        s["tone"].update(levels=4, picture="logo", keep_letters_empty=keep)
        data = client.ok("POST", "/api/engrave/preview", {"path": str(flat), "settings": s, "max_px": 300})
        sizes[keep] = sum(l["nodes"] for l in data["layers"])
    assert sizes[True] != sizes[False]


def test_the_window_has_the_keep_letters_empty_checkbox_shown_only_for_a_tone_logo():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    grey_group = html.split('id="grp-bands"', 1)[1].split("</fieldset>", 1)[0]
    assert re.search(r'<label[^>]*id="row-letters"[^>]*hidden[^>]*><input type="checkbox" id="e-letters"> '
                     r'<span>Keep letters empty</span></label>', grey_group)
    assert html.count("Keep letters empty") == 1
    assert "$('#e-letters').checked = !!s.tone.keep_letters_empty" in js
    assert "s.tone.keep_letters_empty = $('#e-letters').checked" in js
    assert "$('#row-letters').hidden = !(m === 'tone' && E.logo)" in js
    assert "E.logo = !!r.logo" in js and "E.logo = false" in js


def test_the_setting_goes_through_presets_and_saved_preferences(client, tmp_path):
    s = EngraveSettings()
    s.tone.keep_letters_empty = False
    assert EngraveSettings.from_dict(json.loads(json.dumps(s.to_dict()))).tone.keep_letters_empty is False
    s.save(tmp_path / "p.json")
    assert EngraveSettings.load(tmp_path / "p.json").tone.keep_letters_empty is False
    assert EngraveSettings().to_dict()["tone"]["keep_letters_empty"] is True
    assert client.ok("GET", "/api/state")["engrave_defaults"]["tone"]["keep_letters_empty"] is True
    client.ok("POST", "/api/prefs", {"engrave": s.to_dict()})
    assert client.ok("GET", "/api/prefs")["engrave"]["tone"]["keep_letters_empty"] is False
