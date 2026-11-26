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

import pytest
from PIL import Image

from universalconvert import convert, raster_io
from universalconvert.app import server as srv
from universalconvert.settings import EngraveSettings

STATIC = Path(srv.STATIC_DIR)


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
    assert photo["targets"][-3:] == ["laser:tone", "laser:hatch", "laser:outline"]
    assert {"png", "webp", "pdf"} <= set(photo["targets"])

    assert files["small.png"]["detail"] == "300 x 200 px"
    assert "png" not in files["small.png"]["targets"] and "jpeg" in files["small.png"]["targets"]

    pdf = files["scan.pdf"]
    assert (pdf["kind"], pdf["format"], pdf["detail"], pdf["frames"]) == ("pdf", "PDF", "8.50 x 11.00 in, 2 pages", 2)
    assert pdf["targets"][-3:] == ["laser:tone", "laser:hatch", "laser:outline"]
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
    settings = EngraveSettings().to_dict()
    settings["prep"]["width_mm"] = 40.0
    data = client.ok("POST", "/api/engrave/preview", {
        "path": str(samples / "photo.jpg"), "settings": settings, "view": "colors", "max_px": 400})
    img = png_info(data["image"]).convert("RGB")
    colours = {"#{:02x}{:02x}{:02x}".format(*rgb) for _n, rgb in img.getcolors(1 << 20)}
    assert {l["color"] for l in data["layers"]} <= colours | {"#000000"}


def test_preview_never_exceeds_the_settings_own_resolution_and_sizes_follow_height(client, samples):
    settings = EngraveSettings().to_dict()
    settings["prep"]["height_mm"] = 20.0
    settings["tone"]["resolution"] = 2.0
    data = client.ok("POST", "/api/engrave/preview", {
        "path": str(samples / "photo.jpg"), "settings": settings, "view": "result", "max_px": 900})
    assert abs(data["height_mm"] - 20.0) < 1e-6 and abs(data["width_mm"] - 30.0) < 1e-6
    img = png_info(data["image"])
    assert img.width <= 62 and img.height <= 42          # 30 mm x 2 px per mm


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
        s = EngraveSettings().to_dict()
        s["prep"]["width_mm"] = width
        client.ok("POST", "/api/engrave/preview", {"path": str(path), "settings": s, "max_px": 300})
    assert len(calls) == 1
    path.write_bytes(path.read_bytes() + b"\x00")          # changed file: decoded again
    time.sleep(0.01)
    client.ok("POST", "/api/engrave/preview", {"path": str(path), "settings": EngraveSettings().to_dict(), "max_px": 300})
    assert len(calls) == 2


def test_preview_of_a_pdf_page(client, samples):
    s = EngraveSettings().to_dict()
    s["prep"]["width_mm"] = 50.0
    data = client.ok("POST", "/api/engrave/preview", {"path": str(samples / "scan.pdf"), "frame": 1, "settings": s, "max_px": 300})
    assert abs(data["width_mm"] / data["height_mm"] - 8.5 / 11) < 0.01
    status, err = client.post("/api/engrave/preview", {"path": str(samples / "scan.pdf"), "frame": 5, "settings": s})
    assert status == 400 and err["error"]


def test_preview_does_not_change_the_callers_settings(client, samples):
    s = EngraveSettings().to_dict()
    before = json.dumps(s, sort_keys=True)
    client.ok("POST", "/api/engrave/preview", {"path": str(samples / "photo.jpg"), "settings": s, "max_px": 200})
    assert json.dumps(s, sort_keys=True) == before
