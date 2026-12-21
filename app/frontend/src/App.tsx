import React, { useState, useEffect, useMemo, useRef } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  LineChart, Line
} from 'recharts';
import {
  Sparkles, Database, User, Sun, Moon, Zap, BarChart3, Layers, Sliders,
  Award, CheckCircle2, Clock, RotateCcw, Play, ArrowUpDown, Search, ShoppingCart,
  Heart, Filter, ChevronRight, Package, TrendingUp, Cpu, HardDrive, ShieldCheck,
  ArrowUpRight, RefreshCw, Tag, ExternalLink, ThumbsUp, Plus, Info, Check
} from 'lucide-react';
import { fetchSampleUsers, fetchRecommendations, fetchMetrics, runSimulation, login, recordInteraction, fetchCleanDemo } from './services/api';
import { BENCHMARK_METRICS, PENDING_MODELS } from './data/benchmark';
import ArchitectureDiagram from './components/ArchitectureDiagram';
import ModelArchitectureDiagram from './components/ModelArchitectureDiagram';
import { ProductImage } from './components/common/ProductImage';
import type { Product, SampleUser, ResolvedUser, SimResult } from './types';

function LoginScreen({ onLogin }: { onLogin: (token: string, username: string) => void }) {
  const [username, setUsername] = useState('demo');
  const [password, setPassword] = useState('demo123');
  const [register, setRegister] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async () => {
    setBusy(true); setError(null);
    try {
      const data = await login(username, password, register);
      onLogin(data.token, data.username);
    } catch (e: any) {
      setError(e?.message || 'Đăng nhập thất bại');
    } finally { setBusy(false); }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex items-center justify-center p-4">
      <div className="w-full max-w-sm bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-4">
        <div className="flex items-center gap-2 text-lg font-extrabold"><Package className="h-5 w-5 text-indigo-500" /> HYBRID<span className="text-indigo-500">.REC</span></div>
        <div className="text-xs text-slate-400">Đăng nhập để gợi ý theo lịch sử tương tác của bạn.</div>
        <input value={username} onChange={e => setUsername(e.target.value)} placeholder="Username" className="w-full px-3 py-2 rounded-lg bg-slate-800 border border-slate-700 text-sm outline-none" />
        <input type="password" value={password} onChange={e => setPassword(e.target.value)} placeholder="Password" className="w-full px-3 py-2 rounded-lg bg-slate-800 border border-slate-700 text-sm outline-none" />
        {error && <div className="text-xs text-red-400">{error}</div>}
        <button onClick={submit} disabled={busy} className="w-full py-2 rounded-lg bg-indigo-600 text-sm font-semibold disabled:opacity-60">{busy ? '...' : register ? 'Đăng ký' : 'Đăng nhập'}</button>
        <button onClick={() => { setRegister(!register); setError(null); }} className="w-full text-xs text-indigo-400">{register ? 'Đã có tài khoản? Đăng nhập' : 'Chưa có tài khoản? Đăng ký'}</button>
        <div className="text-[10px] text-slate-500">Demo mặc định: demo / demo123</div>
      </div>
    </div>
  );
}

const MODELS = [
  { id: 'lightgcn', name: 'LightGCN (graph CF)', type: 'Graph CF', desc: '5-core combined, factors=64, 3 layers (full-catalog eval)' },
  { id: 'als', name: 'ALS (implicit)', type: 'Collaborative', desc: '5-core combined, factors=64, Hit@10 0.6578' },
  { id: 'bpr', name: 'BPR (pairwise MF)', type: 'Collaborative', desc: '5-core combined, factors=64, Hit@10 0.5397' },
  { id: 'sbert', name: 'SBERT Content-Based', type: 'Content', desc: 'all-MiniLM-L6-v2, 768-d over 930,677 items' },
  { id: 'late_fusion', name: 'Late Fusion (ALS + SBERT)', type: 'Hybrid (α<1)', desc: 'Linear α·ALS + (1−α)·SBERT; α=1 collapses to ALS' },
];

export default function App() {
  const [theme, setTheme] = useState<'dark' | 'light'>('light');
  const [activeTab, setActiveTab] = useState<'store' | 'leaderboard' | 'simulator' | 'architecture'>('store');
  const [customerId, setCustomerId] = useState<string>('demo');
  const [token, setToken] = useState<string>(localStorage.getItem('datn_token') || '');
  const [authUser, setAuthUser] = useState<string>(localStorage.getItem('datn_user') || '');
  const [model, setModel] = useState<string>('lightgcn');
  const [alpha, setAlpha] = useState<number>(0.65);
  const [topK, setTopK] = useState<number>(10);
  const [itemsMeta, setItemsMeta] = useState<Product[]>([]);
  const [latencyMs, setLatencyMs] = useState<number>(0);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [sampleUsers, setSampleUsers] = useState<SampleUser[]>([]);
  const [resolvedUser, setResolvedUser] = useState<ResolvedUser | null>(null);
  const [userHistory, setUserHistory] = useState<number[]>([]);
  const [recError, setRecError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [cartItems, setCartItems] = useState<any[]>([]);
  const [showCart, setShowCart] = useState<boolean>(false);
  const [showWishlist, setShowWishlist] = useState<boolean>(false);
  const [modelStatus, setModelStatus] = useState<Record<string,string>>({});
  const [sbertDim, setSbertDim] = useState<number | null>(null);
  const [wishlistItems, setWishlistItems] = useState<any[]>([]);
  const [selectedItem, setSelectedItem] = useState<any>(null);
  const [historyInput, setHistoryInput] = useState<string>('');
  const [historyInfo, setHistoryInfo] = useState<{ size: number; source: string }>({ size: 0, source: 'none' });

  const cartCount = cartItems.reduce((s, it) => s + (it.qty || 1), 0);
  const wishlist = new Set(wishlistItems.map(it => it.item_idx));
  const toggleWishlist = (item: any) => setWishlistItems(ws => ws.some(w => w.item_idx === item.item_idx) ? ws.filter(w => w.item_idx !== item.item_idx) : [...ws, item]);
  const addToCart = (item: any) => setCartItems(cs => {
    const i = cs.findIndex(c => c.item_idx === item.item_idx);
    if (i >= 0) { const n=[...cs]; n[i]={...n[i], qty:(n[i].qty||1)+1}; return n; }
    return [...cs, { ...item, qty: 1 }];
  });

  // Simulator
  const [simUsers, setSimUsers] = useState<number>(2000);
  const [simNegs, setSimNegs] = useState<number>(99);
  const [isSimulating, setIsSimulating] = useState<boolean>(false);
  const [simProgress, setSimProgress] = useState<number>(0);
  const [simResults, setSimResults] = useState<SimResult | null>(null);
  const [simError, setSimError] = useState<string | null>(null);

  // Clean demo (listwise model)
  const [cleanRows, setCleanRows] = useState<any[]>([]);
  const [cleanCounts, setCleanCounts] = useState<any>(null);
  const [cleanOffset, setCleanOffset] = useState<number>(0);
  const [cleanN, setCleanN] = useState<number>(100);
  const [cleanLoading, setCleanLoading] = useState<boolean>(false);
  const [cleanError, setCleanError] = useState<string | null>(null);
  const [cleanSelected, setCleanSelected] = useState<number>(0);

  // Leaderboard
  const [sortField, setSortField] = useState<string>('hr10');
  const [sortAsc, setSortAsc] = useState<boolean>(false);

  const isDark = theme === 'dark';
  const bg = isDark ? 'bg-slate-950 text-slate-100' : 'bg-slate-50 text-slate-900';
  const card = isDark ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200';
  const muted = isDark ? 'text-slate-400' : 'text-slate-500';
  const border = isDark ? 'border-slate-800' : 'border-slate-200';

  useEffect(() => {
    fetchSampleUsers(12).then(d => {
      if (d.users?.length) {
        setSampleUsers(d.users);
        setCustomerId(d.users[0].customer_id);
      }
    }).catch(() => {});
  }, []);

  const fetchRecs = async (cid = customerId, mdl = model, a = alpha) => {
    setIsLoading(true);
    setRecError(null);
    try {
      const hist = historyInput.split(/[\s,]+/).map(s => parseInt(s, 10)).filter(n => Number.isFinite(n) && n >= 0);
      const data = await fetchRecommendations({ customer_id: cid, model: mdl, k: topK, alpha: a, history: hist.length ? hist : userHistory, token: token || undefined });
      setItemsMeta(data.items_meta || []);
      setLatencyMs(data.latency_ms || 0);
      setModelStatus(data.model_status || {});
      setSbertDim(typeof data.sbert_dim === 'number' ? data.sbert_dim : null);
      setHistoryInfo({ size: Number(data.history_size || 0), source: String(data.history_source || 'none') });
      if (data.message) setRecError(data.message);
      if (data.customer_id) setResolvedUser({ customer_id: data.customer_id, user_idx: data.user_idx, user_status: data.user_status || 'Verified' });
    } catch (e: any) {
      console.error(e);
      setRecError(e?.message || 'Failed to fetch recommendations. Is the API running?');
      setItemsMeta([]);
    } finally { setIsLoading(false); }
  };

  useEffect(() => { if (token) fetchRecs(customerId, model, alpha); }, [token, customerId, model, topK]);

  // Re-run when the alpha slider settles (debounced) so the fusion weight
  // visibly changes the ranking instead of waiting for the button click.
  const firstAlpha = useRef(true);
  useEffect(() => {
    if (firstAlpha.current) { firstAlpha.current = false; return; }
    const t = window.setTimeout(() => { if (token) fetchRecs(customerId, model, alpha); }, 400);
    return () => window.clearTimeout(t);
  }, [alpha]);

  const runSim = async () => {
    setIsSimulating(true);
    setSimError(null);
    setSimResults(null);
    setSimProgress(5);
    const t = setInterval(() => setSimProgress(p => (p < 90 ? p + 3 : p)), 200);
    try {
      const data = await runSimulation({ users: simUsers, negatives: simNegs, alpha });
      setSimResults(data);
      setSimProgress(100);
    } catch (e: any) {
      setSimError(e?.message || 'Failed');
      setSimProgress(0);
    } finally {
      clearInterval(t);
      setIsSimulating(false);
    }
  };

  const sortedLeaderboard = useMemo(() => {
    return [...BENCHMARK_METRICS].sort((a: any, b: any) => sortAsc ? a[sortField] - b[sortField] : b[sortField] - a[sortField]);
  }, [sortField, sortAsc]);

  const handleSort = (field: string) => {
    if (sortField === field) setSortAsc(!sortAsc);
    else { setSortField(field); setSortAsc(false); }
  };

  const onItemClick = async (item: any) => {
    setSelectedItem(item);
    if (!token) return;
    try {
      const r = await recordInteraction(token, item.item_idx, 'view');
      setHistoryInfo({ size: Number(r.history_size || 0), source: 'demo_login' });
      await fetchRecs(customerId, model, alpha);
    } catch (e: any) { setRecError(e?.message || 'Không lưu được tương tác'); }
  };

  const onLogin = (newToken: string, username: string) => {
    localStorage.setItem('datn_token', newToken);
    localStorage.setItem('datn_user', username);
    setToken(newToken); setAuthUser(username); setCustomerId(username);
  };

  const loadCleanDemo = async (off = cleanOffset, n = cleanN) => {
    setCleanLoading(true); setCleanError(null);
    try {
      const d = await fetchCleanDemo(n, off);
      setCleanRows(d.rows || []);
      setCleanCounts(d['hit@10_counts'] || null);
      setCleanOffset(d.offset ?? off);
    } catch (e: any) {
      setCleanError(e?.message || 'Không tải được demo');
    } finally { setCleanLoading(false); }
  };

  useEffect(() => { if (activeTab === 'clean' && cleanRows.length === 0 && !cleanLoading) loadCleanDemo(0, 100); }, [activeTab]);

  if (!token) return <LoginScreen onLogin={onLogin} />;

  return (
    <div className={`min-h-screen ${bg}`}>
      {/* Compact Single-Row Header */}
      <header className={`sticky top-0 z-30 border-b ${isDark ? 'bg-slate-950/90 border-slate-800' : 'bg-white/90 border-slate-200'} backdrop-blur`}>
        <div className="max-w-7xl mx-auto px-3 h-12 flex items-center justify-between gap-3">
          <div className="flex items-center gap-4">
            <div className="flex items-center gap-1.5 font-extrabold text-base tracking-tight shrink-0">
              <Package className="h-5 w-5 text-indigo-600" />
              <span>HYBRID.<span className="text-indigo-600">REC</span></span>
            </div>
            <nav className="hidden sm:flex items-center gap-1">
              {[
                { id: 'store', label: 'Storefront' },
                { id: 'clean', label: 'Model Demo' },
                { id: 'leaderboard', label: 'Benchmarks' },
                { id: 'simulator', label: 'Simulator' },
                { id: 'architecture', label: 'Architecture' },
              ].map(t => (
                <button key={t.id} onClick={() => setActiveTab(t.id as any)}
                  className={`px-2.5 py-1 rounded-md text-xs font-semibold transition-colors ${
                    activeTab === t.id
                      ? 'bg-indigo-600 text-white'
                      : `${muted} hover:bg-slate-200/60 dark:hover:bg-slate-800`
                  }`}>
                  {t.label}
                </button>
              ))}
            </nav>
          </div>
          <div className={`hidden md:flex flex-1 max-w-xs items-center gap-1.5 px-2.5 py-1 rounded-md border ${border} ${isDark ? 'bg-slate-900' : 'bg-slate-100'}`}>
            <Search className="h-3.5 w-3.5 text-slate-400" />
            <input value={searchQuery} onChange={e => setSearchQuery(e.target.value)} className="flex-1 bg-transparent outline-none text-xs" placeholder="Filter results..." />
          </div>
          <div className="flex items-center gap-1.5">
            <button onClick={() => { setShowWishlist(true); setShowCart(false); }} className={`p-1.5 rounded-md border ${border} relative`} title="Wishlist">
              <Heart className={`h-4 w-4 ${wishlist.size ? 'text-pink-500 fill-pink-500' : ''}`} />
              {wishlist.size > 0 && <span className="absolute -top-1 -right-1 h-3.5 w-3.5 rounded-full bg-pink-500 text-white text-[9px] flex items-center justify-center">{wishlist.size}</span>}
            </button>
            <button onClick={() => { setShowCart(true); setShowWishlist(false); }} className={`p-1.5 rounded-md border ${border} relative`} title="Cart">
              <ShoppingCart className="h-4 w-4" />
              {cartCount > 0 && <span className="absolute -top-1 -right-1 h-3.5 w-3.5 rounded-full bg-indigo-600 text-white text-[9px] flex items-center justify-center">{cartCount}</span>}
            </button>
            <button onClick={() => setTheme(isDark ? 'light' : 'dark')} className={`p-1.5 rounded-md border ${border}`} title="Toggle theme">
              {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>
        <div className="sm:hidden flex gap-1 px-3 pb-2 overflow-x-auto">
          {[
            { id: 'store', label: 'Store' },
            { id: 'clean', label: 'Model' },
            { id: 'leaderboard', label: 'Benchmarks' },
            { id: 'simulator', label: 'Simulator' },
            { id: 'architecture', label: 'Arch' },
          ].map(t => (
            <button key={t.id} onClick={() => setActiveTab(t.id as any)}
              className={`px-2.5 py-1 rounded text-xs font-medium ${activeTab === t.id ? 'bg-indigo-600 text-white' : muted}`}>
              {t.label}
            </button>
          ))}
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-3 py-3">
        {activeTab === 'store' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
            {/* Compact Sidebar */}
            <aside className="lg:col-span-3 space-y-2.5">
              <div className={`${card} border rounded-lg p-3`}>
                <div className="flex items-center justify-between mb-2">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-indigo-600">Recommendation Studio</h3>
                  {latencyMs > 0 && <span className={`text-[10px] font-mono ${muted}`}>{latencyMs}ms</span>}
                </div>
                <div className="flex items-center justify-between mb-2">
                  <span className="text-[11px] text-slate-500">User: <b className="text-indigo-600">{authUser}</b></span>
                  <button onClick={() => { localStorage.removeItem('datn_token'); localStorage.removeItem('datn_user'); setToken(''); setAuthUser(''); }}
                    className="text-[10px] px-2 py-0.5 rounded border text-red-500">Logout</button>
                </div>
                <label className="text-[11px] font-medium text-slate-500 block mb-0.5">Model</label>
                <select value={model} onChange={e => setModel(e.target.value)}
                  className={`w-full px-2.5 py-1.5 rounded-md border ${border} ${isDark ? 'bg-slate-800' : 'bg-slate-50'} text-xs mb-2`}>
                  {MODELS.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}
                </select>
                <div className="grid grid-cols-2 gap-2 mb-2">
                  <div>
                    <label className="text-[11px] font-medium text-slate-500 block mb-0.5">Alpha: {Math.round(alpha * 100)}%</label>
                    <input type="range" min="0" max="0.8" step="0.05" value={alpha}
                      onChange={e => { const v = parseFloat(e.target.value); setAlpha(v); fetchRecs(customerId, model, v); }}
                      className="w-full" />
                  </div>
                  <div>
                    <label className="text-[11px] font-medium text-slate-500 block mb-0.5">Top K: {topK}</label>
                    <input type="range" min="4" max="20" step="2" value={topK}
                      onChange={e => setTopK(Number(e.target.value))}
                      className="w-full" />
                  </div>
                </div>
                {model === 'late_fusion' && <div className="text-[10px] text-amber-600 mb-2">α·CF + (1−α)·SBERT</div>}
                <label className="text-[11px] font-medium text-slate-500 block mb-0.5">History IDs (optional)</label>
                <input value={historyInput} onChange={e => setHistoryInput(e.target.value)}
                  placeholder="e.g. 12, 45, 103"
                  className={`w-full px-2.5 py-1.5 rounded-md border ${border} ${isDark ? 'bg-slate-800' : 'bg-slate-50'} text-xs mb-2.5`} />
                <div className="flex gap-1.5">
                  <button onClick={() => fetchRecs(customerId, model, alpha)}
                    className="flex-1 py-1.5 rounded-md bg-indigo-600 text-white text-xs font-semibold hover:bg-indigo-700 transition-colors">
                    {isLoading ? 'Loading...' : 'Get Recommendations'}
                  </button>
                  <button onClick={() => { setHistoryInput(''); setSearchQuery(''); setCartItems([]); setWishlistItems([]); setSelectedItem(null); setShowCart(false); setShowWishlist(false); }}
                    className={`px-2.5 py-1.5 rounded-md border ${border} text-xs`} title="Reset UI state"><RotateCcw className="h-3.5 w-3.5" /></button>
                </div>
                {recError && <div className="mt-2 text-[11px] text-red-600 bg-red-50 border border-red-200 rounded p-1.5">{recError}</div>}
                {resolvedUser && (
                  <div className={`mt-2.5 pt-2 border-t ${border} text-[11px] ${muted} space-y-0.5`}>
                    <div className="flex justify-between">
                      <span className="truncate font-mono">{resolvedUser.customer_id}</span>
                      <span className="text-emerald-600 font-medium">{resolvedUser.user_status}</span>
                    </div>
                    <div>Tương tác: {historyInfo.size} ({historyInfo.source === 'demo_login' ? 'history + clicks' : historyInfo.source}){sbertDim ? ` · SBERT ${sbertDim}d` : ''}</div>
                    {modelStatus[model] && <div className="text-[10px] truncate opacity-80">{modelStatus[model]}</div>}
                  </div>
                )}
              </div>
              {/* Sample users as compact chips */}
              <div className={`${card} border rounded-lg p-3`}>
                <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1.5">Sample Users</h3>
                <div className="flex flex-wrap gap-1">
                  {sampleUsers.slice(0, 6).map((u, i) => (
                    <button key={i} onClick={() => setCustomerId(u.customer_id)}
                      className={`text-[11px] font-mono px-2 py-0.5 rounded border ${border} ${
                        customerId === u.customer_id ? 'bg-indigo-600 text-white border-indigo-600' : (isDark ? 'hover:bg-slate-800' : 'hover:bg-slate-100')
                      }`}>
                      {(u.label || u.customer_id).slice(0, 12)}
                    </button>
                  ))}
                </div>
              </div>
            </aside>

            {/* Compact Product grid */}
            <section className="lg:col-span-9">
              <div className="flex items-center justify-between mb-2">
                <h2 className="text-base font-bold">Recommended for You</h2>
                <span className={`text-xs ${muted}`}>{(searchQuery ? itemsMeta.filter(it => [it.title,it.brand,it.category].join(' ').toLowerCase().includes(searchQuery.toLowerCase())) : itemsMeta).length} items{searchQuery ? ' (filtered)' : ''}</span>
              </div>
              {!isLoading && itemsMeta.length === 0 && (
                <div className={`${card} border rounded-lg p-4 text-sm ${muted}`}>
                  <div className="font-semibold text-slate-300 mb-1">Chưa có sản phẩm hiển thị</div>
                  <div>Tab Store cần artifact/catalog local (`artifacts_combined`) để load sản phẩm thật. Dùng tab <b className="text-indigo-400">Model Demo</b> để xem demo model chốt (có sản phẩm gợi ý sáng lên).</div>
                </div>
              )}
              {isLoading ? (
                <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-5 gap-2.5">
                  {Array.from({ length: 10 }).map((_, i) => (
                    <div key={i} className={`${card} border rounded-lg p-2.5 animate-pulse`}>
                      <div className="h-28 bg-slate-200 rounded mb-2" />
                      <div className="h-3 bg-slate-200 rounded mb-1.5" />
                      <div className="h-2.5 bg-slate-200 rounded w-2/3" />
                    </div>
                  ))}
                </div>
              ) : (
                <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-5 gap-2.5">
                  {(searchQuery ? itemsMeta.filter(it => [it.title,it.brand,it.category].join(' ').toLowerCase().includes(searchQuery.toLowerCase())) : itemsMeta).map((item) => (
                    <div key={item.item_idx} className={`${card} border border-emerald-400/40 rounded-lg overflow-hidden hover:shadow-[0_0_0_2px_rgba(52,211,153,0.25)] shadow-[0_0_14px_rgba(52,211,153,0.08)] transition-all cursor-pointer flex flex-col`} onClick={() => onItemClick(item)}>
                      <div className={`h-28 ${isDark ? 'bg-slate-800/80' : 'bg-white'} flex items-center justify-center relative border-b ${border}`}>
                        <div className="absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-400 border border-emerald-500/30 text-[9px] font-bold">GỢI Ý</div>
                        <ProductImage item={item} />
                        <button onClick={(e) => { e.stopPropagation(); toggleWishlist(item); }}
                          className={`absolute top-1.5 right-1.5 p-1 rounded-full ${isDark ? 'bg-slate-900' : 'bg-white'} border ${border} shadow-sm`}>
                          <Heart className={`h-3.5 w-3.5 ${wishlist.has(item.item_idx) ? 'text-pink-500 fill-pink-500' : 'text-slate-400'}`} />
                        </button>
                      </div>
                      <div className="p-2.5 flex-1 flex flex-col justify-between">
                        <div>
                          <div className="text-[9px] font-semibold text-indigo-600 uppercase tracking-wide truncate mb-0.5">{item.category || 'Product'}</div>
                          <h4 className="text-xs font-semibold line-clamp-2 leading-snug mb-1">{item.title}</h4>
                          {item.brand && <div className="text-[11px] text-slate-500 truncate">{item.brand}</div>}
                        </div>
                        <div className="flex items-center justify-between mt-2 pt-1.5 border-t border-slate-100 dark:border-slate-800">
                          <span className="text-xs font-bold text-emerald-600">{item.price || '—'}</span>
                          <button onClick={async (e) => { e.stopPropagation(); addToCart(item); if (token) { try { const r = await recordInteraction(token, item.item_idx, 'cart'); setHistoryInfo({ size: Number(r.history_size || 0), source: 'demo_login' }); } catch {} } }} className="text-[11px] px-2 py-0.5 rounded bg-indigo-600 text-white hover:bg-indigo-700">+ Cart</button>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>
        )}

        {activeTab === 'clean' && (
          <div className="space-y-3">
            <div className={`${card} border rounded-lg p-4`}>
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-lg font-bold">Model Demo</h2>
                  <p className={`text-xs ${muted} mt-1`}>Model chốt: <b className="text-indigo-500">listwise_mlp_10ep</b> + 2 baseline ALS/SASRec. Sản phẩm được model gợi ý (top-10) sẽ <span className="text-emerald-400 font-semibold">sáng lên</span>. (Demo dùng candidate 1+100 nội bộ nên không có ảnh/tên sản phẩm thật.)</p>
                </div>
                <div className="flex items-center gap-2">
                  <label className={`text-xs ${muted}`}>Mẫu bắt đầu</label>
                  <input type="number" value={cleanOffset} onChange={e=>setCleanOffset(Number(e.target.value||0))} className={`w-24 px-2 py-1.5 rounded border ${border} ${isDark?'bg-slate-800':'bg-white'} text-xs`} />
                  <label className={`text-xs ${muted}`}>Số mẫu</label>
                  <input type="number" value={cleanN} onChange={e=>setCleanN(Number(e.target.value||10))} className={`w-16 px-2 py-1.5 rounded border ${border} ${isDark?'bg-slate-800':'bg-white'} text-xs`} />
                  <button onClick={()=>loadCleanDemo(cleanOffset, cleanN)} className="px-3 py-1.5 rounded-md bg-indigo-600 text-white text-xs font-semibold">{cleanLoading?'Loading...':'Chạy demo'}</button>
                  <button onClick={()=>{const o=cleanOffset+cleanN; setCleanOffset(o); loadCleanDemo(o, cleanN);}} className={`px-3 py-1.5 rounded-md border ${border} text-xs`}>Mẫu tiếp</button>
                  <button onClick={()=>{setCleanN(100); loadCleanDemo(cleanOffset, 100);}} className={`px-3 py-1.5 rounded-md border border-emerald-500/40 text-emerald-400 text-xs`}>So sánh 100 mẫu</button>
                </div>
              </div>
              {cleanError && <div className="mt-2 text-xs text-red-400">{cleanError}</div>}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mt-4">
                <div className={`p-3 rounded-lg border ${border}`}><div className={`text-xs ${muted}`}>ALS (baseline 1)</div><div className="text-2xl font-extrabold">{cleanCounts ? `${cleanCounts.ALS}/${cleanRows.length}` : '-'}</div><div className={`text-[11px] ${muted}`}>Hit@10 {cleanCounts ? `(${((cleanCounts.ALS/cleanRows.length)*100).toFixed(1)}%)` : ''}</div></div>
                <div className={`p-3 rounded-lg border ${border}`}><div className={`text-xs ${muted}`}>SASRec (baseline 2)</div><div className="text-2xl font-extrabold">{cleanCounts ? `${cleanCounts.SASRec}/${cleanRows.length}` : '-'}</div><div className={`text-[11px] ${muted}`}>Hit@10 {cleanCounts ? `(${((cleanCounts.SASRec/cleanRows.length)*100).toFixed(1)}%)` : ''}</div></div>
                <div className={`p-3 rounded-lg border border-emerald-500/50 ${isDark?'bg-emerald-950/20':'bg-emerald-50'} shadow-[0_0_0_1px_rgba(16,185,129,.2)]`}><div className={`text-xs ${muted}`}>listwise_mlp_10ep (model chốt - tốt nhất)</div><div className="text-2xl font-extrabold text-emerald-500">{cleanCounts ? `${cleanCounts.listwise_mlp_10ep}/${cleanRows.length}` : '-'}</div><div className={`text-[11px] ${muted}`}>Hit@10 {cleanCounts ? `(${((cleanCounts.listwise_mlp_10ep/cleanRows.length)*100).toFixed(1)}%)` : ''}</div></div>
              </div>
              <div className={`mt-3 p-3 rounded-lg ${isDark?'bg-emerald-950/20 border border-emerald-500/20':'bg-emerald-50 border border-emerald-200'}`}>
  <div className="text-sm font-semibold text-emerald-400">Kết quả full test (2.428.022 user, sạch, 1+100)</div>
  <div className="text-xs mt-1">ALS: <b>68.87%</b> Hit@10 (0.6887) | SASRec: <b>70.70%</b> (0.7070) | <span className="text-emerald-400 font-bold">listwise (model chốt): 76.61% (0.7661) — tốt nhất</span></div>
  <div className={`text-[11px] ${muted} mt-1`}>Mẫu nhỏ có thể dao động; dùng "So sánh 100 mẫu" hoặc tăng số mẫu để thấy xu hướng.</div>
</div>
            </div>

            {cleanRows.length > 0 && (
              <div className={`${card} border rounded-lg p-4`}>
                <div className="flex items-center justify-between gap-2 mb-3">
                  <div>
                    <h3 className="text-sm font-bold">Sản phẩm được gợi ý cho user #{cleanRows[cleanSelected]?.row ?? cleanRows[0].row}</h3>
                    <p className={`text-[11px] ${muted}`}>Top-10 sản phẩm model demo gợi ý (sáng xanh). Viền vàng = sản phẩm đúng (ground truth).</p>
                  </div>
                  <select value={cleanSelected} onChange={e=>setCleanSelected(Number(e.target.value))} className={`px-2 py-1.5 rounded border ${border} ${isDark?'bg-slate-800':'bg-white'} text-xs`}>
                    {cleanRows.map((r:any, idx:number)=>(<option key={r.row} value={idx}>User row #{r.row}</option>))}
                  </select>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-3">
                  {((cleanRows[cleanSelected]?.top10_products) || (cleanRows[cleanSelected]?.top10_demo_candidates || []).map((cid:number, rank:number)=>({candidate:cid,rank:rank+1,name:`Sản phẩm #${cid}`,category:'Product',brand:'',price:'',image:`https://picsum.photos/seed/item-${cid}-${cleanOffset}/300/300`,is_ground_truth:cid===0}))).map((p:any) => {
                    const isGT = !!p.is_ground_truth;
                    return (
                      <div key={`${p.candidate}-${p.rank}`} className={`relative rounded-xl border p-3 transition-all ${isGT ? 'border-amber-400 bg-amber-500/10 shadow-[0_0_0_2px_rgba(251,191,36,0.25)]' : 'border-emerald-400/70 bg-emerald-500/10 shadow-[0_0_18px_rgba(52,211,153,0.18)]'}`}>
                        <div className="absolute -top-2 -left-2 h-6 w-6 rounded-full bg-indigo-600 text-white text-[10px] font-bold flex items-center justify-center">#{p.rank}</div>
                        {isGT && <div className="absolute -top-2 right-2 px-1.5 py-0.5 rounded-full bg-amber-400 text-black text-[9px] font-bold">ĐÚNG</div>}
                        <div className={`aspect-square rounded-lg mb-2 overflow-hidden ${isDark?'bg-slate-800':'bg-slate-100'}`}>
                          <img src={p.image} alt={p.name} className="w-full h-full object-cover" loading="lazy" />
                        </div>
                        <div className="text-xs font-semibold truncate" title={p.name}>{p.name}</div>
                        <div className={`text-[10px] ${muted} truncate`}>{p.category}{p.brand ? ` · ${p.brand}` : ''}</div>
                        <div className="flex items-center justify-between mt-2">
                          <span className={`text-[11px] font-semibold ${muted}`}>{p.price || ''}</span>
                          <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${isGT ? 'bg-amber-400/20 text-amber-300 border border-amber-400/30' : 'bg-emerald-500/15 text-emerald-400 border border-emerald-500/30'}`}>{isGT ? 'HIT' : 'GỢI Ý'}</span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            <div className={`${card} border rounded-lg overflow-hidden`}>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead className={isDark?'bg-slate-800/60':'bg-slate-50'}>
                    <tr>
                      <th className="text-left px-3 py-2 text-xs text-slate-500">Row</th>
                      <th className="text-left px-3 py-2 text-xs text-slate-500">Rank ALS</th>
                      <th className="text-left px-3 py-2 text-xs text-slate-500">Rank SASRec</th>
                      <th className="text-left px-3 py-2 text-xs text-slate-500">Rank Listwise</th>
                      <th className="text-left px-3 py-2 text-xs text-slate-500">ALS</th>
                      <th className="text-left px-3 py-2 text-xs text-slate-500">SASRec</th>
                      <th className="text-left px-3 py-2 text-xs text-slate-500">Demo</th>
                    </tr>
                  </thead>
                  <tbody>
                    {cleanRows.map((r:any, idx:number) => {
                      const hit = !!r['hit@10_listwise_demo'];
                      return (
                        <tr key={r.row} onClick={()=>setCleanSelected(idx)} className={`cursor-pointer ${idx===cleanSelected ? (isDark?'bg-indigo-950/30':'bg-indigo-50') : ''} ${hit ? (isDark ? 'bg-emerald-950/20' : 'bg-emerald-50/50') : ''}`}>
                          <td className={`px-3 py-2 font-mono text-xs ${hit ? 'border-l-4 border-emerald-400' : ''}`}>#{r.row}</td>
                          <td className="px-3 py-2">{r.gt_rank_als}</td>
                          <td className="px-3 py-2">{r.gt_rank_sasrec}</td>
                          <td className="px-3 py-2 font-bold">{r.gt_rank_listwise_demo}</td>
                          <td className="px-3 py-2">{r['hit@10_als'] ? <span className="px-2 py-0.5 rounded-full text-[11px] font-bold bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">GỢI Ý ĐÚNG</span> : <span className="px-2 py-0.5 rounded-full text-[11px] font-bold bg-red-500/10 text-red-400 border border-red-500/20">MISS</span>}</td>
                          <td className="px-3 py-2">{r['hit@10_sasrec'] ? <span className="px-2 py-0.5 rounded-full text-[11px] font-bold bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">GỢI Ý ĐÚNG</span> : <span className="px-2 py-0.5 rounded-full text-[11px] font-bold bg-red-500/10 text-red-400 border border-red-500/20">MISS</span>}</td>
                          <td className="px-3 py-2">{hit ? <span className="px-2 py-0.5 rounded-full text-[11px] font-bold bg-emerald-500/15 text-emerald-400 border border-emerald-500/30 shadow-[0_0_0_2px_rgba(52,211,153,0.08)]">GỢI Ý ĐÚNG</span> : <span className="px-2 py-0.5 rounded-full text-[11px] font-bold bg-red-500/10 text-red-400 border border-red-500/20">MISS</span>}</td>
                        </tr>
                      );
                    })}
                    {cleanRows.length===0 && !cleanLoading && <tr><td colSpan={7} className={`px-3 py-6 text-center text-sm ${muted}`}>Bấm "Chạy demo" để tải kết quả.</td></tr>}
                  </tbody>
                </table>
              </div>
            </div>
            <div className={`text-xs ${muted}`}>Full test (2.428.022 user): ALS 0.6887/0.5351, SASRec 0.7070/0.4900, listwise 0.7661/0.5830 (HR@10/NDCG@10). Demo dùng score sạch 1+100 đã chấm sẵn.</div>
          </div>
        )}

        {activeTab === 'leaderboard' && (
          <div className="space-y-3">
            <div className={`text-[11px] ${muted}`}>Protocol: 1 positive + 99 negatives · N=5000 users · min_interactions=3</div>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-2.5">
              <div className={`${card} border rounded-lg p-3`}>
                <div className="text-[11px] text-slate-500">Main Model (Best Deep)</div>
                <div className="text-sm font-bold text-indigo-600">DCN Early Fusion V3</div>
                <div className="text-[11px] text-emerald-600 font-mono mt-0.5">Recall@10: 0.9004 · NDCG@10: 0.7305</div>
              </div>
              <div className={`${card} border rounded-lg p-3`}>
                <div className="text-[11px] text-slate-500">Best Linear Hybrid</div>
                <div className="text-sm font-bold">Late Fusion V3</div>
                <div className="text-[11px] font-mono mt-0.5">Recall@10: 0.7736 · 0.35/0.35/0.30</div>
              </div>
              <div className={`${card} border rounded-lg p-3`}>
                <div className="text-[11px] text-slate-500">Best CF Baseline</div>
                <div className="text-sm font-bold">ALS + BPR Blend</div>
                <div className="text-[11px] text-slate-500 font-mono mt-0.5">Recall@10: 0.7370 · ALS: 0.6752</div>
              </div>
              <div className={`${card} border rounded-lg p-3`}>
                <div className="text-[11px] text-slate-500">Content Space</div>
                <div className="text-sm font-bold">SBERT 768-d</div>
                <div className="text-[11px] text-slate-500 font-mono mt-0.5">Metadata + Reviewer · 2.46M items</div>
              </div>
            </div>

            <div className={`${card} border rounded-lg overflow-hidden`}>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead className={`${isDark ? 'bg-slate-800' : 'bg-slate-100'} text-[11px] uppercase`}>
                    <tr>
                      <th className="py-2 px-3 text-left">Model</th>
                      <th className="py-2 px-3 text-left">Type</th>
                      <th className="py-2 px-3 cursor-pointer" onClick={() => handleSort('hr10')}>Recall@10</th>
                      <th className="py-2 px-3">NDCG@10</th>
                      <th className="py-2 px-3">MRR</th>
                      <th className="py-2 px-3 text-right">Time</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                    {sortedLeaderboard.map((row: any, idx: number) => (
                      <tr key={idx} className={row.bestDeep ? (isDark ? 'bg-indigo-950/40' : 'bg-indigo-50') : ''}>
                        <td className="py-2 px-3 font-medium">
                          {row.model}
                          {row.bestDeep && <span className="text-[10px] bg-indigo-100 text-indigo-700 px-1.5 py-0.5 rounded ml-1.5">Main Model</span>}
                          {row.note && <div className="text-[10px] text-slate-400 font-normal">{row.note}</div>}
                        </td>
                        <td className="py-2 px-3 text-slate-500">{row.type}</td>
                        <td className="py-2 px-3 font-bold text-indigo-600">{row.hr10.toFixed(4)}</td>
                        <td className="py-2 px-3 text-emerald-600">{row.ndcg10.toFixed(4)}</td>
                        <td className="py-2 px-3 text-pink-600">{row.mrr.toFixed(4)}</td>
                        <td className="py-2 px-3 text-right text-slate-400">{row.timeSec}s</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {PENDING_MODELS.length > 0 && (
              <div className={`${card} border rounded-lg p-3`}>
                <h3 className="text-xs font-bold mb-1">Pending Models</h3>
                {PENDING_MODELS.map((m: any, i: number) => (
                  <div key={i} className="text-[11px] text-slate-500">{m.model} — {m.status}</div>
                ))}
              </div>
            )}
          </div>
        )}

        {activeTab === 'simulator' && (
          <div className="max-w-3xl mx-auto space-y-6">
            <div className={`${card} border rounded-xl p-6`}>
              <h3 className="text-lg font-bold mb-2">A/B Testing Simulator</h3>
              <p className="text-sm text-slate-500 mb-4">Simulate Leave-One-Out evaluation: 1 positive + N negatives per user.</p>
              <div className="grid grid-cols-2 gap-4 mb-4">
                <div>
                  <label className="text-xs font-medium text-slate-500 block mb-1">Users: {simUsers}</label>
                  <input type="range" min="500" max="5000" step="500" value={simUsers} onChange={e => setSimUsers(Number(e.target.value))} className="w-full" />
                </div>
                <div>
                  <label className="text-xs font-medium text-slate-500 block mb-1">Negatives: {simNegs}</label>
                  <input type="range" min="19" max="99" step="20" value={simNegs} onChange={e => setSimNegs(Number(e.target.value))} className="w-full" />
                </div>
              </div>
              <button onClick={runSim} disabled={isSimulating}
                className="px-5 py-2.5 bg-indigo-600 text-white text-sm font-medium rounded-lg hover:bg-indigo-700 disabled:opacity-50">
                {isSimulating ? 'Running...' : 'Run Simulation'}
              </button>
              {isSimulating && (
                <div className="mt-3">
                  <div className="w-full bg-slate-200 h-2 rounded-full overflow-hidden">
                    <div className="bg-indigo-600 h-full transition-all" style={{ width: `${simProgress}%` }} />
                  </div>
                  <div className="text-right text-xs text-slate-500 mt-1">{simProgress}%</div>
                </div>
              )}
              {simError && <div className="mt-3 text-sm text-red-600">{simError}</div>}
              {simResults && !isSimulating && (
                <div className="mt-4">
                  <table className="w-full text-sm">
                    <thead className="border-b">
                      <tr>
                        <th className="py-2 px-3 text-left">Model</th>
                        <th className="py-2 px-3">HR@5</th>
                        <th className="py-2 px-3">HR@10</th>
                        <th className="py-2 px-3">NDCG@10</th>
                        <th className="py-2 px-3">MRR</th>
                      </tr>
                    </thead>
                    <tbody>
                      {[...simResults.models].sort((a: any, b: any) => b.hr10 - a.hr10).map((row: any, idx: number) => (
                        <tr key={idx} className={idx === 0 ? 'bg-indigo-50' : ''}>
                          <td className="py-2 px-3 font-medium">{row.name} {idx === 0 && '🏆'}</td>
                          <td className="py-2 px-3">{row.hr5.toFixed(4)}</td>
                          <td className="py-2 px-3 font-bold text-indigo-600">{row.hr10.toFixed(4)}</td>
                          <td className="py-2 px-3 text-emerald-600">{row.ndcg10.toFixed(4)}</td>
                          <td className="py-2 px-3 text-pink-600">{row.mrr.toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        )}

        {activeTab === 'architecture' && (
          <div className="max-w-5xl mx-auto space-y-6">
            <ArchitectureDiagram isDark={isDark} />
            <ModelArchitectureDiagram isDark={isDark} />
          </div>
        )}
      </main>

      {selectedItem && (() => {
        const primary = ['brand','category','price','asin','metadata_source','feature'];
        const longFields = ['description','also_buy','also_view','product_text'];
        const skip = new Set(['item_idx','orig_item_idx','title','in_stock', ...primary, ...longFields]);
        const extra = Object.keys(selectedItem || {}).filter(k => !skip.has(k) && selectedItem[k] != null && String(selectedItem[k]).trim() !== '');
        const fmt = (v: any) => { const s = String(v ?? ''); return s.length > 1200 ? s.slice(0, 1200) + '…' : s; };
        return (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4" onClick={() => setSelectedItem(null)}>
          <div className={`${card} border rounded-xl max-w-2xl w-full p-5 max-h-[85vh] overflow-y-auto`} onClick={e => e.stopPropagation()}>
            <div className="flex items-start justify-between gap-3 mb-3">
              <div className="flex items-start gap-3">
                <div className={`w-20 h-24 shrink-0 rounded-lg border ${border} ${isDark ? 'bg-slate-800' : 'bg-white'} flex items-center justify-center overflow-hidden`}>
                  <ProductImage item={selectedItem} className="w-full h-full object-contain p-1" iconClassName="h-8 w-8 text-slate-300" />
                </div>
                <div>
                  <h3 className="text-lg font-bold">{selectedItem.title || `Item ${selectedItem.item_idx}`}</h3>
                  <div className={`text-[11px] ${muted}`}>Item ID (compact): {selectedItem.item_idx}{selectedItem.orig_item_idx != null ? ` · Orig ID: ${selectedItem.orig_item_idx}` : ''}</div>
                </div>
              </div>
              <button onClick={() => setSelectedItem(null)} className={`px-2 py-1 rounded border ${border} text-sm shrink-0`}>Close</button>
            </div>
            <div className="text-sm grid grid-cols-1 sm:grid-cols-2 gap-x-4 gap-y-1">
              {selectedItem.brand && <div><span className={muted}>Brand:</span> {selectedItem.brand}</div>}
              {selectedItem.category && <div><span className={muted}>Category:</span> {selectedItem.category}</div>}
              {selectedItem.price && <div><span className={muted}>Price:</span> <span className="text-emerald-600 font-semibold">{selectedItem.price}</span></div>}
              {selectedItem.asin && <div><span className={muted}>ASIN:</span> {selectedItem.asin}</div>}
              {selectedItem.metadata_source && <div><span className={muted}>Source:</span> {selectedItem.metadata_source}</div>}
              {selectedItem.feature && <div className="sm:col-span-2"><span className={muted}>Feature:</span> {fmt(selectedItem.feature)}</div>}
            </div>
            {selectedItem.description && <div className="mt-3"><div className={`text-xs font-semibold mb-1 ${muted}`}>Description</div><p className={`text-xs whitespace-pre-wrap ${isDark ? 'text-slate-300' : 'text-slate-700'}`}>{fmt(selectedItem.description)}</p></div>}
            {selectedItem.also_buy && <div className="mt-3"><div className={`text-xs font-semibold mb-1 ${muted}`}>Also Buy</div><div className={`text-[11px] font-mono whitespace-pre-wrap break-all ${muted}`}>{fmt(selectedItem.also_buy)}</div></div>}
            {selectedItem.also_view && <div className="mt-3"><div className={`text-xs font-semibold mb-1 ${muted}`}>Also View</div><div className={`text-[11px] font-mono whitespace-pre-wrap break-all ${muted}`}>{fmt(selectedItem.also_view)}</div></div>}
            {selectedItem.product_text && <div className="mt-3"><div className={`text-xs font-semibold mb-1 ${muted}`}>Product Text (raw)</div><div className={`text-[11px] font-mono whitespace-pre-wrap break-all max-h-40 overflow-y-auto p-2 rounded border ${border} ${isDark ? 'bg-slate-800/60' : 'bg-slate-50'}`}>{fmt(selectedItem.product_text)}</div></div>}
            {extra.length > 0 && <div className="mt-3"><div className={`text-xs font-semibold mb-1 ${muted}`}>Other metadata</div><div className="text-[11px] space-y-0.5">{extra.map(k => <div key={k}><span className={muted}>{k}:</span> <span className="font-mono break-all">{fmt(selectedItem[k])}</span></div>)}</div></div>}
            <div className="flex gap-2 mt-4">
              <button onClick={() => { addToCart(selectedItem); }} className="px-4 py-2 rounded-lg bg-indigo-600 text-white text-sm">Add to Cart</button>
              <button onClick={() => toggleWishlist(selectedItem)} className={`px-4 py-2 rounded-lg border ${border} text-sm`}>
                {wishlist.has(selectedItem.item_idx) ? 'Remove Wishlist' : 'Add to Wishlist'}
              </button>
            </div>
          </div>
        </div>
        );
      })()}

      {(showCart || showWishlist) && (
        <div className="fixed inset-0 z-50 flex justify-end bg-black/40" onClick={() => { setShowCart(false); setShowWishlist(false); }}>
          <div className={`${card} border-l w-full max-w-md h-full overflow-y-auto p-4`} onClick={e => e.stopPropagation()}>
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-lg font-bold">{showCart ? `Cart (${cartCount})` : `Wishlist (${wishlistItems.length})`}</h3>
              <div className="flex gap-2">
                <button onClick={() => showCart ? setCartItems([]) : setWishlistItems([])} className={`px-2 py-1 rounded border ${border} text-xs`}>Clear</button>
                <button onClick={() => { setShowCart(false); setShowWishlist(false); }} className={`px-2 py-1 rounded border ${border} text-xs`}>Close</button>
              </div>
            </div>
            {showCart ? (
              cartItems.length === 0 ? <div className={`text-sm ${muted}`}>Cart is empty.</div> :
              <div className="space-y-2">
                {cartItems.map(it => (
                  <div key={it.item_idx} className={`flex items-start justify-between gap-2 p-2 rounded border ${border}`}>
                    <div className="text-sm"><div className="font-medium line-clamp-1">{it.title || `Item ${it.item_idx}`}</div><div className={`text-xs ${muted}`}>{it.price || ''} · qty {it.qty || 1}</div></div>
                    <div className="flex gap-1">
                      <button onClick={() => addToCart(it)} className={`px-2 py-1 rounded border ${border} text-xs`}>+</button>
                      <button onClick={() => setCartItems(cs => cs.filter(c => c.item_idx !== it.item_idx))} className={`px-2 py-1 rounded border ${border} text-xs`}>Remove</button>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              wishlistItems.length === 0 ? <div className={`text-sm ${muted}`}>Wishlist is empty.</div> :
              <div className="space-y-2">
                {wishlistItems.map(it => (
                  <div key={it.item_idx} className={`flex items-start justify-between gap-2 p-2 rounded border ${border}`}>
                    <div className="text-sm"><div className="font-medium line-clamp-1">{it.title || `Item ${it.item_idx}`}</div><div className={`text-xs ${muted}`}>{it.brand || it.category || ''}</div></div>
                    <div className="flex gap-1">
                      <button onClick={() => addToCart(it)} className="px-2 py-1 rounded bg-indigo-600 text-white text-xs">Add</button>
                      <button onClick={() => toggleWishlist(it)} className={`px-2 py-1 rounded border ${border} text-xs`}>Remove</button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      <footer className={`border-t py-4 text-center text-xs ${muted}`}>
        HYBRID.REC © 2026 — Deep Hybrid Recommender System. 8GB RAM CPU Optimized.
      </footer>
    </div>
  );
}