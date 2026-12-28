import React, { useEffect, useState } from 'react';
import { Package, Sparkles, LogOut, RefreshCw, ArrowRight } from 'lucide-react';
import { fetchSampleUsers, fetchRecommendations, login, fetchCleanDemo } from './services/api';
import { ProductImage } from './components/common/ProductImage';
import type { Product, SampleUser } from './types';

function Login({ onLogin }: { onLogin: (token: string, username: string) => void }) {
  const [username, setUsername] = useState('demo');
  const [password, setPassword] = useState('demo123');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const submit = async () => {
    setBusy(true); setError('');
    try {
      const data = await login(username, password);
      onLogin(data.token, data.username);
    } catch (e: any) {
      setError(e?.message || 'Đăng nhập thất bại');
    } finally { setBusy(false); }
  };

  return (
    <div className="min-h-screen bg-slate-50 flex items-center justify-center p-4">
      <div className="w-full max-w-sm rounded-2xl border border-slate-200 bg-white p-7 shadow-sm space-y-4">
        <div className="flex items-center gap-2 text-xl font-black tracking-tight">
          <span className="grid h-9 w-9 place-items-center rounded-xl bg-indigo-600 text-white"><Package size={18} /></span>
          HYBRID<span className="text-indigo-600">.REC</span>
        </div>
        <p className="text-sm text-slate-500">Gợi ý sản phẩm từ lịch sử tương tác.</p>
        <input className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2.5 text-sm outline-none focus:border-indigo-500" value={username} onChange={e => setUsername(e.target.value)} placeholder="Tên đăng nhập" />
        <input type="password" className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2.5 text-sm outline-none focus:border-indigo-500" value={password} onChange={e => setPassword(e.target.value)} placeholder="Mật khẩu" />
        {error && <div className="text-xs text-red-600">{error}</div>}
        <button onClick={submit} disabled={busy} className="w-full rounded-lg bg-indigo-600 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-60">
          {busy ? 'Đang vào...' : 'Đăng nhập'}
        </button>
        <div className="text-center text-[11px] text-slate-400">Demo: demo / demo123</div>
      </div>
    </div>
  );
}

function ProductCard({ item, onClick }: { item: Product; onClick: () => void }) {
  return (
    <button onClick={onClick} className="group flex flex-col overflow-hidden rounded-xl border border-slate-200 bg-white text-left transition hover:border-emerald-400 hover:shadow-[0_0_0_2px_rgba(52,211,153,0.16)]">
      <div className="relative h-36 bg-white">
        <ProductImage item={item} className="h-full w-full object-contain p-3" iconClassName="h-10 w-10 text-slate-300" />
        <span className="absolute left-2 top-2 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-bold text-emerald-700">GỢI Ý</span>
      </div>
      <div className="flex flex-1 flex-col gap-1 border-t border-slate-100 p-3">
        <div className="truncate text-[10px] font-semibold uppercase tracking-wide text-indigo-600">{item.category || 'Sản phẩm'}</div>
        <div className="line-clamp-2 text-sm font-semibold leading-snug text-slate-800">{item.title}</div>
        <div className="mt-auto flex items-center justify-between pt-1">
          <span className="text-xs font-bold text-emerald-600">{item.price || '—'}</span>
          <span className="text-[11px] text-slate-400 group-hover:text-emerald-600">Xem →</span>
        </div>
      </div>
    </button>
  );
}

function DemoCard({ p }: { p: any }) {
  const isGT = !!p.is_ground_truth;
  const [broken, setBroken] = useState(false);
  return (
    <div className={`relative overflow-hidden rounded-xl border p-2 transition ${isGT ? 'border-amber-400 bg-amber-50' : 'border-emerald-300 bg-emerald-50/70'}`}>
      <span className={`absolute left-2 top-2 z-10 grid h-6 w-6 place-items-center rounded-full text-[11px] font-bold text-white ${isGT ? 'bg-amber-500' : 'bg-emerald-600'}`}>{p.rank}</span>
      {isGT && <span className="absolute right-2 top-2 z-10 rounded-full bg-amber-400 px-2 py-0.5 text-[10px] font-bold text-amber-950">ĐÚNG</span>}
      <div className="aspect-square overflow-hidden rounded-lg bg-white">
        {p.image && !broken ? (
          <img src={p.image} alt={p.name} loading="lazy" referrerPolicy="no-referrer" onError={() => setBroken(true)} className="h-full w-full object-contain p-2" />
        ) : (
          <div className="grid h-full w-full place-items-center text-slate-300"><Package size={28} /></div>
        )}
      </div>
      <div className="mt-2 line-clamp-2 text-xs font-semibold leading-snug text-slate-800" title={p.name}>{p.name}</div>
      <div className="mt-1 truncate text-[10px] text-slate-500">{[p.category, p.brand].filter(Boolean).join(' · ')}</div>
      <div className="mt-1 flex items-center justify-between">
        <span className="text-xs font-bold text-emerald-700">{p.price || ''}</span>
        <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${isGT ? 'bg-amber-200 text-amber-900' : 'bg-emerald-200 text-emerald-800'}`}>{isGT ? 'HIT' : 'GỢI Ý'}</span>
      </div>
    </div>
  );
}

export default function App() {
  const [token, setToken] = useState(localStorage.getItem('datn_token') || '');
  const [user, setUser] = useState(localStorage.getItem('datn_user') || 'demo');
  const [tab, setTab] = useState<'store' | 'demo'>('demo');
  const [items, setItems] = useState<Product[]>([]);
  const [samples, setSamples] = useState<SampleUser[]>([]);
  const [cid, setCid] = useState('demo');
  const [loading, setLoading] = useState(false);
  const [historyText, setHistoryText] = useState('');
  const [storeMsg, setStoreMsg] = useState('');

  const [rows, setRows] = useState<any[]>([]);
  const [counts, setCounts] = useState<any>(null);
  const [demoModel, setDemoModel] = useState('listwise_mlp_3b_sbert');
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState(0);
  const [demoLoading, setDemoLoading] = useState(false);

  useEffect(() => {
    fetchSampleUsers(8).then(d => {
      if (d.users?.length) { setSamples(d.users); setCid(d.users[0].customer_id); }
    }).catch(() => {});
  }, []);

  const parseHistory = (text: string) =>
    Array.from(
      new Set(
        text
          .split(/[\s,]+/)
          .map(s => s.trim())
          .filter(Boolean)
          .map(s => Number(s))
          .filter(n => Number.isInteger(n) && n >= 0)
      )
    );

  const loadRecs = async (histOverride?: number[], customer = cid) => {
    setLoading(true);
    try {
      const history = histOverride ?? parseHistory(historyText);
      const data = await fetchRecommendations({ customer_id: customer, model: 'best', k: 10, alpha: 0.65, history });
      setItems(data.items_meta || []);
      setStoreMsg(data.message || '');
    } catch { setItems([]); setStoreMsg('Không tải được gợi ý'); }
    finally { setLoading(false); }
  };

  const loadDemo = async (off = 0, n = 50) => {
    setDemoLoading(true);
    try {
      const d = await fetchCleanDemo(n, off);
      setRows(d.rows || []);
      setCounts(d['hit@10_counts'] || null);
      setDemoModel(d['demo_model'] || 'listwise_mlp_3b_sbert');
      setOffset(d.offset ?? off);
      setSelected(0);
    } catch { setRows([]); setCounts(null); }
    finally { setDemoLoading(false); }
  };

  useEffect(() => { if (token && tab === 'store') loadRecs(); }, [token, tab]);
  useEffect(() => { if (token && tab === 'demo' && rows.length === 0) loadDemo(0, 50); }, [token, tab]);

  const onLogin = (t: string, u: string) => {
    localStorage.setItem('datn_token', t); localStorage.setItem('datn_user', u);
    setToken(t); setUser(u); setCid(u);
  };
  const logout = () => {
    localStorage.removeItem('datn_token'); localStorage.removeItem('datn_user');
    setToken(''); setUser('demo'); setItems([]); setRows([]); setCounts(null);
  };
  const clickItem = async (item: Product) => {
    const hist = parseHistory(historyText);
    if (!hist.includes(item.item_idx)) hist.push(item.item_idx);
    setHistoryText(hist.join(', '));
    await loadRecs(hist);
  };

  if (!token) return <Login onLogin={onLogin} />;

  const row = rows[selected] || null;
  const total = rows.length || 1;
  const pct = (k: string) => counts ? Math.round((counts[k] / total) * 100) : 0;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/90 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-4">
          <div className="flex items-center gap-1.5 font-black tracking-tight">
            <span className="grid h-8 w-8 place-items-center rounded-lg bg-indigo-600 text-white"><Package size={17} /></span>
            <span className="text-base">HYBRID<span className="text-indigo-600">.REC</span></span>
          </div>
          <nav className="flex gap-1 rounded-lg bg-slate-100 p-1">
            {([['demo', 'Model Demo'], ['store', 'Gợi ý']] as const).map(([id, label]) => (
              <button key={id} onClick={() => setTab(id)} className={`rounded-md px-3 py-1.5 text-xs font-semibold transition ${tab === id ? 'bg-white text-indigo-700 shadow-sm' : 'text-slate-500 hover:text-slate-800'}`}>{label}</button>
            ))}
          </nav>
          <div className="flex items-center gap-2">
            <span className="hidden text-xs text-slate-500 sm:inline">{user}</span>
            <button onClick={logout} title="Đăng xuất" className="rounded-lg border border-slate-200 p-2 text-slate-500 hover:text-red-600"><LogOut size={15} /></button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-5">
        {tab === 'demo' && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div>
                <h1 className="flex items-center gap-2 text-xl font-black"><Sparkles size={19} className="text-indigo-600" /> Model Demo</h1>
                <p className="mt-1 text-xs text-slate-500">Model chốt: <b className="text-indigo-600">{demoModel}</b> · so với ALS / SASRec trên cùng tập test 1+100.</p>
              </div>
              <div className="flex gap-2">
                <button onClick={() => loadDemo(0, 50)} className="rounded-lg bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-700">{demoLoading ? '...' : '50 mẫu'}</button>
                <button onClick={() => loadDemo(offset + 50, 50)} className="flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-600">Tiếp <ArrowRight size={13} /></button>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-3">
              {[
                ['ALS', 'ALS', 'border-slate-200', 'text-slate-700', '68.87%'],
                ['SASRec', 'SASRec', 'border-slate-200', 'text-slate-700', '70.70%'],
                ['Listwise + SBERT (chốt)', demoModel, 'border-emerald-400 bg-emerald-50', 'text-emerald-700', '80.09%'],
              ].map(([label, key, box, color, full]) => (
                <div key={key} className={`rounded-xl border p-3 ${box}`}>
                  <div className="text-[11px] text-slate-500">{label}</div>
                  <div className={`text-2xl font-black ${color}`}>{counts && counts[key] != null ? `${pct(key)}%` : '—'}</div>
                  <div className="text-[11px] text-slate-400">Hit@10 · {counts && counts[key] != null ? `${counts[key]}/${rows.length}` : `full test: ${full}`}</div>
                </div>
              ))}
            </div>

            {row && (
              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-sm font-bold">User #{row.row} · top-10 từ model</div>
                    <div className="text-[11px] text-slate-500">Xanh = gợi ý · vàng = sản phẩm đúng (ground truth)</div>
                  </div>
                  <div className="flex max-w-full gap-1 overflow-x-auto">
                    {rows.slice(0, 20).map((r: any, i: number) => {
                      const hit = r['hit@10_demo_model'] ?? r[`hit@10_${demoModel}`] ?? r['hit@10_listwise_demo'];
                      return (
                      <button key={r.row} onClick={() => setSelected(i)} className={`shrink-0 rounded-md px-2 py-1 text-[11px] font-semibold ${i === selected ? 'bg-indigo-600 text-white' : hit ? 'bg-emerald-100 text-emerald-700' : 'bg-slate-100 text-slate-500'}`}>#{r.row}</button>
                    ); })}
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 md:grid-cols-5">
                  {((row.top10_products || []).length ? row.top10_products : (row.top10_demo_candidates || []).map((cid: number, i: number) => ({ candidate: cid, rank: i + 1, name: `#${cid}`, category: '', brand: '', price: '', image: '', is_ground_truth: cid === 0 }))).map((p: any) => <DemoCard key={`${p.candidate}-${p.rank}`} p={p} />)}
                </div>
              </div>
            )}
            <div className="text-[11px] text-slate-400">Full test (2.428.022 user, 1+100, chấm 1 lần): ALS 0.6887 / 0.5351 · SASRec 0.7070 / 0.4900 · Listwise 2 nhánh 0.7661 / 0.5830 · <b className="text-slate-600">Listwise + SBERT (chốt) 0.8009 / 0.6122</b> (HR@10 / NDCG@10).</div>
          </div>
        )}

        {tab === 'store' && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h1 className="text-xl font-black">Gợi ý cho bạn</h1>
                <p className="mt-1 text-xs text-slate-500">Realtime demo: <b className="text-indigo-600">best</b> (tự dùng 3 nhánh ALS+SASRec+SBERT khi có embedding; thiếu thì fallback 2 nhánh) · nhập lịch sử hoặc click sản phẩm để gợi ý lại.</p>
              </div>
              <button onClick={() => loadRecs()} className="flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-600"><RefreshCw size={13} className={loading ? 'animate-spin' : ''} /> Gợi ý từ lịch sử</button>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-3">
              <div className="mb-1.5 flex items-center justify-between">
                <label className="text-xs font-semibold text-slate-700">Lịch sử tương tác (item ID)</label>
                <button onClick={() => { setHistoryText(''); loadRecs([]); }} className="text-[11px] text-slate-400 hover:text-red-600">Xóa</button>
              </div>
              <input value={historyText} onChange={e => setHistoryText(e.target.value)} placeholder="Ví dụ: 12, 45, 103" className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs outline-none focus:border-indigo-500" />
              <div className="mt-1.5 text-[11px] text-slate-400">Cách nhau bằng dấu phẩy. Để trống = user mới → gợi ý phổ biến (mostpop). Tối thiểu 5 ID để dùng listwise.</div>
              {storeMsg && <div className="mt-2 rounded-lg bg-indigo-50 px-2.5 py-1.5 text-[11px] text-indigo-700">{storeMsg}</div>}
            </div>
            <div className="flex flex-wrap gap-1">
              {samples.map(u => (
                <button key={u.customer_id} onClick={() => { setCid(u.customer_id); setHistoryText(''); loadRecs([], u.customer_id); }} className={`rounded-lg border px-2.5 py-1 text-[11px] font-mono ${cid === u.customer_id ? 'border-indigo-600 bg-indigo-600 text-white' : 'border-slate-200 bg-white text-slate-500'}`}>{(u.label || u.customer_id).slice(0, 12)}</button>
              ))}
            </div>
            {loading ? (
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-5">{Array.from({ length: 10 }).map((_, i) => <div key={i} className="h-72 animate-pulse rounded-xl border border-slate-200 bg-white" />)}</div>
            ) : items.length ? (
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-5">{items.map(it => <ProductCard key={it.item_idx} item={it} onClick={() => clickItem(it)} />)}</div>
            ) : (
              <div className="rounded-xl border border-dashed border-slate-300 bg-white p-8 text-center text-sm text-slate-500">Chưa có sản phẩm. Chuyển sang <b className="text-indigo-600">Model Demo</b> để xem kết quả model chốt.</div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
