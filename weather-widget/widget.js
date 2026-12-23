// Weather where the person is: now, the next 6 hours, the next 3 days. Glass panes over a sky that follows the weather.
const FULL = { maxWidth: "infinity", maxHeight: "infinity" };
const LEFT = { maxWidth: "infinity", frameAlign: "leading" };
const pin = (...kids) => ZStack({ align: "topLeading", ...FULL, frameAlign: "topLeading" }, kids);
const box = (x, y, w, h, ...kids) => ZStack({ align: "topLeading", width: w, height: h, frameAlign: "topLeading", offset: { x, y } }, kids);
const dice = seed => () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const draw = (d, w, h, paint) => Path({ d, width: w, height: h, ...paint });
const line = (color, lineWidth = 2) => ({ stroke: color, lineWidth, lineCap: "round" });
const onGrid = s => s.match(/[A-Z][^A-Z]*/g).map(c => [c[0], ...(c.slice(1).match(/[\d.]+/g) || []).map((v, i) => (c[0] === "A" && i > 2 ? +v : v / 20))]);   // a line on a grid of 20 x 20
const SKY_GLYPHS = { low: "M5 17.4C3.3 17.4 2 16.1 2 14.4C2 12.9 3.1 11.6 4.6 11.4C5.3 9.6 7 8.4 9 8.4C11.4 8.4 13.3 10.1 13.7 12.4C14.9 12.7 15.8 13.7 15.8 14.9C15.8 16.3 14.7 17.4 13.3 17.4Z", mid: "M5.6 15.6C3.7 15.6 2.2 14.1 2.2 12.2C2.2 10.5 3.5 9 5.2 8.8C6 6.4 7.9 4.6 10.2 4.6C12.9 4.6 15.1 6.8 15.5 9.6C16.9 9.9 17.8 11.2 17.8 12.6C17.8 14.3 16.6 15.6 15 15.6Z", high: "M5.6 12.4C3.7 12.4 2.2 10.9 2.2 9C2.2 7.3 3.5 5.8 5.2 5.6C6 3.6 7.9 2.2 10.2 2.2C12.9 2.2 15.1 4.2 15.5 6.8C16.9 7.1 17.8 8.2 17.8 9.6C17.8 11.2 16.6 12.4 15 12.4Z",
  sun: "M9.4 6.8C9.9 5.2 11.4 4.2 13 4.2C15.1 4.2 16.8 5.9 16.8 8C16.8 9.1 16.3 10.1 15.6 10.8C15.3 10.7 15.1 10.6 14.9 10.6C14 8.4 11.9 6.9 9.4 6.8Z", rays: "M13 1L13 2.2M17.9 3.1L17.1 3.9M20 8L18.8 8M8.1 3.1L8.9 3.9", moon: "M10.4 6.9C10.5 4.6 11.9 2.7 13.9 2C13.5 4.9 15.6 7.6 18.6 7.7C18.1 9.3 16.9 10.5 15.4 11C15.2 10.9 15.1 10.8 14.9 10.7C14.1 8.7 12.4 7.3 10.4 6.9Z",
  rain: "M6.4 14.6L5.4 17.8M10.4 14.6L9.4 17.8M14.4 14.6L13.4 17.8", drizzle: "M6 14.8L5.7 15.8M10 16.6L9.7 17.6M14 14.8L13.7 15.8", snow: "M6 15.2L6 15.3M10 15.2L10 15.3M14 15.2L14 15.3M8 17.8L8 17.9M12 17.8L12 17.9", fog: "M4 14.9L14 14.9M6 17.6L16 17.6", storm: "M10.8 13.2L7.6 16.6L9.8 16.6L9 19.4L12.6 15.6L10.2 15.6Z" };
const SAY = { clear: "Derült", partly: "Kissé felhős", cloud: "Borult", fog: "Köd", drizzle: "Szitálás", rain: "Eső", snow: "Havazás", storm: "Zivatar" };
const skyGlyph = (kind, font, cloud, sun, wet = cloud, night = false) => { const s = font * 1.2, fill = (k, c) => draw(onGrid(SKY_GLYPHS[k]), s, s, { fill: c }), rule = (k, c, w = 13) => draw(onGrid(SKY_GLYPHS[k]), s, s, line(c, s / w));
  return kind === "clear" ? Icon(night ? "moon" : "sun", { style: "fill", font, color: sun, label: SAY[kind] }) : ZStack({ width: s, height: s, label: SAY[kind] }, kind === "partly" ? [fill("low", cloud), fill(night ? "moon" : "sun", sun), night ? null : rule("rays", sun, 16)] : kind === "cloud" ? fill("mid", cloud) : [fill("high", cloud), kind === "storm" ? fill(kind, sun) : rule(kind, kind === "rain" || kind === "drizzle" ? wet : cloud, kind === "snow" ? 11 : 13)]); };

const INK = "#FFFFFF", SOFT = "#FFFFFFD9", FAINT = "#FFFFFF1A", TRACK = "#FFFFFF33", SUN = "#FFD54A", DROP = "#A6DDFF";
const P = (light, dark) => ({ light, dark });
// The sky for each kind of weather: [where the big number stands, where the panes lie]. White ink passes on both.
const SKIES = {
  clear: [P("#2171D1", "#12437F"), P("#0D4694", "#0A2A57")], partly: [P("#2F70BF", "#1B446F"), P("#1B4A8A", "#102C4E")],
  cloud: [P("#5A7390", "#3A4C62"), P("#384D66", "#222E3E")], fog: [P("#64748A", "#424E5E"), P("#435164", "#28313E")],
  drizzle: [P("#45678F", "#2C435E"), P("#24405F", "#182A40")], rain: [P("#3A5A84", "#263D5B"), P("#1B3150", "#122136")],
  snow: [P("#4D77A9", "#33506F"), P("#2F5480", "#1D344F")], storm: [P("#45456F", "#30304F"), P("#1F1F40", "#15152C")],
  clearNight: ["#26347C", "#0B1238"], cloudyNight: ["#34416A", "#161D36"],
};
const kindOf = c => (c <= 1 ? "clear" : c === 2 ? "partly" : c === 3 ? "cloud" : c <= 48 ? "fog" : c <= 57 ? "drizzle" : c <= 67 ? "rain" : c <= 77 ? "snow" : c <= 82 ? "rain" : c <= 86 ? "snow" : "storm");
const wordOf = (c, day) => (c <= 1 ? (day ? "Napos" : "Derült") : [56, 57, 66, 67].includes(c) ? "Ónos eső" : c >= 80 && c <= 82 ? "Zápor" : c === 85 || c === 86 ? "Hózápor" : SAY[kindOf(c)]);
const glyph = (c, day, font) => skyGlyph(kindOf(c), font, INK, SUN, DROP, !day);
const deg = v => (v == null ? "-" : Math.round(v) + "°");
const unit = ctx => (ctx.units.temperature === "fahrenheit" ? "°F" : "°C");
const t = (s, font, weight = "regular", o = {}) => Text(String(s), { font, weight, color: INK, lineLimit: 1, ...o });
const soft = (s, font, o) => t(s, font, "regular", { color: SOFT, ...o });

// A pane of clear glass: light falls in at the top left, the rim catches it there and at the far corner.
const glass = (w, h, ...kids) => ZStack({ width: w, height: h },
  RoundedRectangle({ radius: "concentric", fill: { linear: ["#FFFFFF33", "#FFFFFF14", "#FFFFFF1F"], from: "topLeading", to: "bottomTrailing" }, width: w, height: h }),
  RoundedRectangle({ radius: "concentric", stroke: { linear: ["#FFFFFFB3", "#FFFFFF26", "#FFFFFF66"], from: "topLeading", to: "bottomTrailing" }, lineWidth: 1, width: w - 1, height: h - 1 }), kids);

// The faint weather over the whole sky: streaks, flakes, stars, banks of mist, or rings round the sun.
const air = (kind, day, W, H, cx, cy) => {
  const r = dice(77), spots = (n, dx, dy) => Array.from({ length: n }, () => { const x = 0.03 + r() * 0.94, y = 0.03 + r() * 0.9; return [["M", x, y], ["L", x + dx / W, y + dy / H]]; }).flat();
  const n = Math.min(80, Math.round(W * H / 900));
  if (kind === "rain" || kind === "drizzle" || kind === "storm") return draw(spots(n, -4, kind === "drizzle" ? 7 : 14), W, H, line(FAINT, 1.5));
  if (kind === "snow") return draw(spots(n, 0, 0.1), W, H, line(FAINT, 5));
  if (kind === "clear" && !day) return draw(spots(n, 0, 0.1), W, H, line(FAINT, 2.5));
  if (kind === "clear") return ZStack([0.62, 0.42].map(k => draw([["A", cx / W, cy / H, k, 0, 360], ["Z"]], W, H, { fill: "#FFFFFF12" })));
  const s = Math.min(W, H) * 0.96;
  return pin(draw(onGrid(SKY_GLYPHS.mid), s, s, { fill: "#FFFFFF0F", offset: { x: W - s * 0.8, y: -s * 0.3 } }), draw(onGrid(SKY_GLYPHS.mid), s, s, { fill: "#FFFFFF0F", offset: { x: -s * 0.35, y: H - s * 0.75 } }));
};
// The weather itself, large: a disc with a soft halo, or the cloud with what falls from it.
const motif = (code, day, x, y, s) => { const kind = kindOf(code);
  return box(x, y, s, s, kind === "clear" && day ? ZStack({ width: s, height: s, label: "Nap" }, Circle({ fill: { radial: ["#FFE9A0", { color: SUN, opacity: 0.35 }, { color: SUN, opacity: 0 }], radius: s / 2 }, width: s, height: s }), Circle({ fill: SUN, width: s * 0.6, height: s * 0.6 })) : glyph(code, day, s / 1.2)); };

const hourText = (ctx, ms, h = "") => { const is12 = ctx.units.hours === 12, zone = ctx.state.w.zone ?? ctx.timeZone, p = new Intl.DateTimeFormat("en-US", { hour: "numeric", hourCycle: is12 ? "h12" : "h23", timeZone: zone }).formatToParts(new Date(ms)), get = k => p.find(x => x.type === k)?.value ?? "";
  return +get("hour") + (h === null ? "" : is12 ? get("dayPeriod")[0].toLowerCase() : h); };
const dayText = (ctx, ms, weekday) => { const s = new Intl.DateTimeFormat("hu-HU", { weekday, timeZone: ctx.state.w.zone ?? ctx.timeZone }).format(new Date(ms + 43200000)); return s[0].toUpperCase() + s.slice(1); };

// What holds at ctx.now: the last reading, or the hour that has begun since then.
const view = ctx => { const w = ctx.state.w; if (!w) return null;
  const hour = w.hours.filter(h => h.at <= ctx.now).pop(), use = hour && hour.at > w.read ? hour : w.now, later = w.hours.filter(h => h.at > ctx.now);
  return { ...use, word: wordOf(use.code, use.day), hours: later.slice(0, 6), rain: later.slice(0, 12), days: w.days.filter(d => d.at > ctx.now), more: w.more, stale: ctx.now - w.loaded > 3600000 ? w.loaded : 0 }; };
const nothing = ctx => (ctx.loadError || ctx.state.err ? "Nincs adat" : "Helymeghatározás");

const hourCell = (ctx, h, w, icon, gap) => VStack({ spacing: gap, width: w }, soft(hourText(ctx, h.at), 13), glyph(h.code, h.day, icon), t(deg(h.temp), 13, "semibold"));
const hoursPane = (ctx, v, w, h, n = 6, gap = 6) => glass(w, h, HStack({ spacing: 0 }, v.hours.slice(0, n).map(x => hourCell(ctx, x, (w - 6) / n, 17, gap))));
const daysPane = (ctx, v, w, h, count) => { const days = v.days.slice(0, count), low = Math.min(...days.map(d => d.lo)), high = Math.max(...days.map(d => d.hi)), bar = w - 24 - 80 - 24 - 34 - 34 - 32, x = k => bar * (k - low) / Math.max(1, high - low), num = { width: 34, frameAlign: "trailing", monospacedDigit: true };
  return glass(w, h, VStack({ spacing: 0, padding: { horizontal: 12 } }, days.map(d => HStack({ spacing: 8, height: (h - 10) / count },
    t(dayText(ctx, d.at, "long"), 15, "semibold", { width: 80, frameAlign: "leading" }), ZStack({ width: 24 }, glyph(d.code, true, 17)), soft(deg(d.lo), 15, num),
    ZStack({ align: "leading", width: bar, height: 8 }, Capsule({ fill: TRACK, width: bar, height: 8 }), Capsule({ fill: SUN, width: Math.max(8, x(d.hi) - x(d.lo)), height: 8, offset: { x: Math.min(x(d.lo), bar - 8) } })), t(deg(d.hi), 15, "semibold", num))))); };
const rainPane = (ctx, v, w, h) => { const wet = v.rain.some(x => x.wet >= 5);
  return glass(w, h, VStack({ align: "leading", spacing: 6, padding: 12, ...FULL }, t(wet ? "Csapadék esélye, %" : "Nem várható csapadék", 15, "semibold", LEFT),
    wet ? Chart({ type: "bar", data: v.rain.map(x => ({ x: hourText(ctx, x.at), y: x.wet })), domain: [0, 100], color: DROP, axisColor: SOFT, barRadius: 3, xAxis: false, yAxis: true, ...FULL }) : HStack({ spacing: 12, ...FULL, frameAlign: "leading" }, Icon("umbrella", { font: 28, style: "duotone", color: INK, fill: DROP, label: "Esernyő" }), soft("a következő 12 órában", 15)))); };
const morePane = (ctx, v, w, h) => glass(w, h, HStack({ spacing: 0, padding: { horizontal: 12 } }, [["Hőérzet", v.more.feels == null ? "-" : Math.round(v.more.feels) + unit(ctx)], ["Szél", v.more.wind == null ? "-" : Math.round(v.more.wind) + (ctx.units.system === "metric" ? " km/h" : " mph")], ["Pára", v.more.damp == null ? "-" : Math.round(v.more.damp) + "%"]]
  .map(([name, value]) => VStack({ align: "leading", spacing: 4, ...LEFT }, soft(name, 13), t(value, 15, "semibold")))));

const lockLine = (ctx, v) => (v ? Math.round(v.temp) + unit(ctx) + " " + v.word : "Időjárás");

widget = {
  layout: 2,
  initialState: { w: null, place: "", err: "" },
  refreshMinutes: 30,
  async load(ctx) {
    let here;
    try { here = await location.current({ maxAge: 600, place: true }); } catch (e) { if (!ctx.state.w) throw e; ctx.state.w = null; ctx.state.place = ""; ctx.state.err = "location"; return; }
    const r = await fetch("https://api.open-meteo.com/v1/forecast?latitude=" + here.latitude.toFixed(2) + "&longitude=" + here.longitude.toFixed(2)
      + "&current=temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code,is_day&hourly=temperature_2m,weather_code,is_day,precipitation_probability&daily=temperature_2m_max,temperature_2m_min,weather_code"
      + "&forecast_days=7&forecast_hours=36&timezone=auto&timeformat=unixtime&temperature_unit=" + ctx.units.temperature + "&wind_speed_unit=" + (ctx.units.system === "metric" ? "kmh" : "mph"));
    if (!r.ok) throw new Error("HTTP " + r.status + " for the forecast: " + (await r.text()).slice(0, 200));
    const d = await r.json(), c = d.current, h = d.hourly, y = d.daily;
    ctx.state.w = { zone: d.timezone, loaded: ctx.now, read: c.time * 1000, now: { temp: c.temperature_2m, code: c.weather_code ?? 3, day: c.is_day !== 0 }, more: { feels: c.apparent_temperature, wind: c.wind_speed_10m, damp: c.relative_humidity_2m },
      hours: h.time.map((s, i) => ({ at: s * 1000, temp: h.temperature_2m[i], code: h.weather_code[i] ?? 3, day: h.is_day?.[i] !== 0, wet: h.precipitation_probability?.[i] ?? 0 })),
      days: y.time.map((s, i) => ({ at: s * 1000, hi: y.temperature_2m_max[i], lo: y.temperature_2m_min[i], code: y.weather_code[i] ?? 3 })) };
    ctx.state.place = here.place?.city ?? here.place?.name ?? ""; ctx.state.err = "";
  },
  actions: { async refresh(ctx) { await widget.load(ctx); } },
  leftOut: { small: ["refresh"] },
  timeline(ctx) { const next = Math.ceil((ctx.now + 1000) / 3600000) * 3600000; return Array.from({ length: 6 }, (_, i) => ({ at: next + i * 3600000, state: {} })); },   // the hours move on between 2 loads
  render(ctx) {
    const W = ctx.width, H = ctx.height, f = ctx.family, v = view(ctx), kind = v ? kindOf(v.code) : "partly", day = v ? v.day : true;
    const [bright, deep] = SKIES[day || !["clear", "partly", "cloud", "fog"].includes(kind) ? kind : kind === "clear" ? "clearNight" : "cloudyNight"];
    const wide = f === "extraWide", M = 16;   // M: the gap between a pane and the edge
    const scene = (x, y, s, content) => ZStack({ ...FULL, fullBleed: true, padding: 0, color: INK, tint: SUN, containerBackground: { linear: [bright, deep], from: wide ? "leading" : "top", to: wide ? "trailing" : "bottom" } },
      air(kind, day, W, H, x + s / 2, y + s / 2), pin(motif(v ? v.code : 2, day, x, y, s)), content);
    const frame = (...kids) => VStack({ align: "leading", spacing: 8, padding: M, ...FULL, frameAlign: "topLeading" }, kids);
    if (!v) return scene(W / 2 - 36, H / 2 - 56, 72, VStack({ ...FULL, padding: 20 }, Spacer(), t(nothing(ctx), 15, "semibold")));
    const temp = font => t(Math.round(v.temp) + unit(ctx), font, "bold", { contentTransition: "numericText", accentable: true });
    const place = ctx.state.place || "Itt", meta = v.stale ? Text({ date: v.stale, style: "relative", font: 15, color: SOFT, lineLimit: 1 }) : t(v.word, 15, "semibold", { minScale: 0.87 });
    const again = Button({ action: "refresh" }, Icon("arrow-clockwise", { font: 17, color: SOFT, label: "Frissítés", width: 32, height: 32, frameAlign: "topTrailing" }));

    if (f === "small") {
      const w = W - 2 * M, cell = (name, code, isDay, value) => VStack({ align: "leading", spacing: 0, width: (w - 6) / 3, frameAlign: "leading" }, HStack({ spacing: 1, height: 20 }, soft(name, 13), ZStack({ width: 15 }, glyph(code, isDay, 15))), t(value, 13, "semibold"));
      return scene(W - 16 - 44, 9, 44, frame(HStack({ height: 34, padding: { leading: 4 }, ...LEFT }, temp(28)),
        glass(w, H - 58 - M, VStack({ spacing: 10 },
          HStack({ spacing: 0 }, [1, 3, 5].map(i => v.hours[i]).filter(Boolean).map(h => cell(hourText(ctx, h.at, null), h.code, h.day, deg(h.temp)))),
          HStack({ spacing: 0 }, v.days.slice(0, 3).map(d => cell(dayText(ctx, d.at, "short"), d.code, true, deg(d.hi))))))));
    }
    if (f === "medium") {
      const right = 154, left = W - 2 * M - 8 - right, h = 70;
      return scene(W - 20 - 32 - 58, 12, 52, frame(HStack({ align: "top", spacing: 12, height: H - 2 * M - 8 - h, padding: { top: 4, horizontal: 4 }, ...LEFT }, temp(34), VStack({ align: "leading", spacing: 7, ...LEFT, padding: { trailing: 60 } }, soft(place, 15, { minScale: 0.87 }), meta), again),
        HStack({ spacing: 8 }, hoursPane(ctx, v, left, h, 5, 4),
          glass(right, h, HStack({ spacing: 0 }, v.days.slice(0, 3).map(d => VStack({ spacing: 4, width: (right - 4) / 3 }, soft(dayText(ctx, d.at, "short"), 13), glyph(d.code, true, 17), t(Math.round(d.hi) + "/" + deg(d.lo), 13, "semibold", { minScale: 0.85 }))))))));
    }
    const col = wide ? (W - 2 * M - 32) / 2 : W - 2 * M, mx = M + col - (wide ? 4 : 36) - 100;
    const head = HStack({ align: "top", height: 96, padding: { top: 4, horizontal: 4 }, width: col }, VStack({ align: "leading", spacing: 2, ...LEFT }, soft(place, 15), temp(48), meta), wide ? null : again);
    if (f === "large") return scene(mx, 14, 96, frame(head, hoursPane(ctx, v, col, 84), daysPane(ctx, v, col, H - 2 * M - 96 - 84 - 16, 3)));
    if (f === "extraLarge") return scene(mx, 14, 96, frame(head, hoursPane(ctx, v, col, 84), daysPane(ctx, v, col, 126, 3), rainPane(ctx, v, col, H - 2 * M - 96 - 84 - 126 - 60 - 32), morePane(ctx, v, col, 60)));
    return scene(mx, 14, 96, HStack({ align: "top", spacing: 32, padding: M, ...FULL },
      VStack({ spacing: 8, width: col }, head, hoursPane(ctx, v, col, 84), rainPane(ctx, v, col, H - 2 * M - 96 - 84 - 16)),
      VStack({ spacing: 8, width: col }, HStack({ align: "top", height: 36, padding: { top: 4, horizontal: 4 }, width: col }, t("Következő 5 nap", 17, "semibold", LEFT), again), daysPane(ctx, v, col, H - 2 * M - 36 - 60 - 16, 5), morePane(ctx, v, col, 60))));
  },
  extraWide: ctx => widget.render(ctx),
  lockScreen: {
    circular: ctx => { const v = view(ctx); return VStack({ spacing: 0 }, v ? glyph(v.code, v.day, 20) : Icon("cloud-sun", { font: 20, label: "Időjárás" }), Text(v ? deg(v.temp) : "-", { font: 17, weight: "semibold", lineLimit: 1, minScale: 0.6 })); },
    rectangular: ctx => { const v = view(ctx), row = (s, o) => Text(s, { font: 15, lineLimit: 1, ...o }); return VStack({ align: "leading", spacing: 0, ...LEFT }, row(lockLine(ctx, v), { weight: "semibold" }),
      v?.hours[5] ? row([2, 5].map(i => hourText(ctx, v.hours[i].at, "h") + " " + deg(v.hours[i].temp)).join(", ")) : null,
      v?.days[0] ? row("Holnap " + Math.round(v.days[0].hi) + "/" + deg(v.days[0].lo), { color: "secondary" }) : row(nothing(ctx), { color: "secondary" })); },
    inline: ctx => Text(lockLine(ctx, view(ctx))),
  },
};
