// dwg-export: reads Sketch2CAD geometry JSON and writes a DWG (AutoCAD 2004, AC1018),
// or reads a DWG back and prints its geometry as JSON.
//
//   dwg-export write <geometry.json> <out.dwg>
//   dwg-export read  <in.dwg>
//
// Exit code 0 on success; on failure prints a message to stderr and exits non-zero.

using System.Text.Json;
using System.Text.Json.Nodes;
using ACadSharp;
using ACadSharp.Entities;
using ACadSharp.IO;
using ACadSharp.Tables;
using ACadSharp.Types.Units;
using CSMath;

static class Program
{
    static int Main(string[] args)
    {
        try
        {
            if (args.Length == 3 && args[0] == "write")
            {
                Write(args[1], args[2]);
                return 0;
            }
            if (args.Length == 2 && args[0] == "read")
            {
                Console.WriteLine(Read(args[1]).ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
                return 0;
            }
            Console.Error.WriteLine("usage: dwg-export write <geometry.json> <out.dwg> | dwg-export read <in.dwg>");
            return 2;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"dwg-export failed: {ex.GetType().Name}: {ex.Message}");
            return 1;
        }
    }

    // ---------- write ----------

    static void Write(string jsonPath, string dwgPath)
    {
        using var json = JsonDocument.Parse(File.ReadAllText(jsonPath));
        var root = json.RootElement;

        string units = root.GetProperty("units").GetString() ?? "";
        if (units != "in")
            throw new InvalidDataException($"units must be \"in\", got \"{units}\"");

        var doc = new CadDocument(ACadVersion.AC1018);
        doc.Header.InsUnits = UnitsType.Inches;                       // $INSUNITS = 1
        doc.Header.LinearUnitFormat = LinearUnitFormat.Architectural; // $LUNITS = 4

        foreach (var e in root.GetProperty("entities").EnumerateArray())
        {
            Entity entity = MakeEntity(e);
            entity.Layer = GetOrCreateLayer(doc, e.GetProperty("layer").GetString() ?? "0");
            doc.Entities.Add(entity);
        }

        double width = root.GetProperty("width").GetDouble();
        double height = root.GetProperty("height").GetDouble();
        doc.Header.ModelSpaceExtMin = new XYZ(0, 0, 0);
        doc.Header.ModelSpaceExtMax = new XYZ(width, height, 0);

        string tmp = dwgPath + ".tmp";
        DwgWriter.Write(tmp, doc, new DwgWriterConfiguration(), OnNotification);
        File.Move(tmp, dwgPath, overwrite: true);
    }

    static Entity MakeEntity(JsonElement e)
    {
        string type = e.GetProperty("type").GetString() ?? "";
        switch (type)
        {
            case "line":
                return new Line(Pt(e.GetProperty("start")), Pt(e.GetProperty("end")));

            case "arc":
                // JSON angles are degrees CCW; ACadSharp stores radians.
                return new Arc
                {
                    Center = Pt(e.GetProperty("center")),
                    Radius = e.GetProperty("radius").GetDouble(),
                    StartAngle = Deg2Rad(e.GetProperty("startAngle").GetDouble()),
                    EndAngle = Deg2Rad(e.GetProperty("endAngle").GetDouble()),
                };

            case "circle":
                return new Circle
                {
                    Center = Pt(e.GetProperty("center")),
                    Radius = e.GetProperty("radius").GetDouble(),
                };

            case "spline":
                var spline = new Spline
                {
                    Degree = e.GetProperty("degree").GetInt32(),
                    Flags = SplineFlags.Planar,
                };
                foreach (var p in e.GetProperty("controlPoints").EnumerateArray())
                    spline.ControlPoints.Add(Pt(p));
                foreach (var k in e.GetProperty("knots").EnumerateArray())
                    spline.Knots.Add(k.GetDouble());
                int expected = spline.ControlPoints.Count + spline.Degree + 1;
                if (spline.Knots.Count != expected)
                    throw new InvalidDataException(
                        $"spline {e.GetProperty("id")}: {spline.Knots.Count} knots, expected {expected}");
                return spline;

            default:
                throw new InvalidDataException($"unsupported entity type \"{type}\"");
        }
    }

    static Layer GetOrCreateLayer(CadDocument doc, string name)
    {
        if (doc.Layers.TryGetValue(name, out Layer? layer) && layer != null)
            return layer;
        layer = new Layer(name);
        doc.Layers.Add(layer);
        return layer;
    }

    static XYZ Pt(JsonElement p) => new XYZ(p[0].GetDouble(), p[1].GetDouble(), 0);

    static double Deg2Rad(double d) => d * Math.PI / 180.0;
    static double Rad2Deg(double r) => r * 180.0 / Math.PI;

    // ---------- read ----------

    static JsonObject Read(string dwgPath)
    {
        CadDocument doc = DwgReader.Read(dwgPath, OnNotification);

        var entities = new JsonArray();
        var counts = new SortedDictionary<string, int>();
        foreach (var ent in doc.Entities)
        {
            JsonObject o = ent switch
            {
                Line l => new JsonObject
                {
                    ["type"] = "line",
                    ["start"] = Arr(l.StartPoint),
                    ["end"] = Arr(l.EndPoint),
                },
                // Arc derives from Circle, so it must be matched first.
                Arc a => new JsonObject
                {
                    ["type"] = "arc",
                    ["center"] = Arr(a.Center),
                    ["radius"] = a.Radius,
                    ["startAngle"] = Rad2Deg(a.StartAngle),
                    ["endAngle"] = Rad2Deg(a.EndAngle),
                },
                Circle c => new JsonObject
                {
                    ["type"] = "circle",
                    ["center"] = Arr(c.Center),
                    ["radius"] = c.Radius,
                },
                Spline s => new JsonObject
                {
                    ["type"] = "spline",
                    ["degree"] = s.Degree,
                    ["controlPoints"] = new JsonArray(s.ControlPoints.Select(p => (JsonNode)Arr(p)).ToArray()),
                    ["knots"] = new JsonArray(s.Knots.Select(k => (JsonNode)JsonValue.Create(k)).ToArray()),
                },
                _ => new JsonObject { ["type"] = "other:" + ent.ObjectName },
            };
            o["id"] = ent.Handle.ToString("X");
            o["layer"] = ent.Layer?.Name;
            entities.Add(o);
            string t = o["type"]!.GetValue<string>();
            counts[t] = counts.GetValueOrDefault(t) + 1;
        }

        var countsJson = new JsonObject();
        foreach (var kv in counts) countsJson[kv.Key] = kv.Value;

        return new JsonObject
        {
            ["version"] = doc.Header.Version.ToString(),
            ["insunits"] = (int)doc.Header.InsUnits,
            ["lunits"] = (int)doc.Header.LinearUnitFormat,
            ["extMin"] = Arr(doc.Header.ModelSpaceExtMin),
            ["extMax"] = Arr(doc.Header.ModelSpaceExtMax),
            ["counts"] = countsJson,
            ["entities"] = entities,
        };
    }

    static JsonArray Arr(XYZ p) => new JsonArray(p.X, p.Y);

    static void OnNotification(object sender, NotificationEventArgs e)
    {
        // Diagnostics go to stderr so stdout stays clean JSON.
        Console.Error.WriteLine($"[acadsharp] {e.NotificationType}: {e.Message}");
    }
}
