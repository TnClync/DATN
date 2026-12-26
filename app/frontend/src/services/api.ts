// API service layer
const BASE = '';

export async function fetchSampleUsers(n = 12) {
  const res = await fetch(`/users/sample?n=${n}`);
  return res.json();
}

export async function fetchModels() {
  const res = await fetch('/models');
  return res.json();
}

export async function login(username: string, password: string, register = false) {
  const res = await fetch(register ? '/auth/register' : '/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function recordInteraction(token: string, item_idx: number, action = 'view') {
  const res = await fetch('/interact', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ token, item_idx, action }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function fetchRecommendations(params: {
  customer_id?: string;
  user_idx?: number;
  model: string;
  k: number;
  alpha: number;
  history?: number[];
  token?: string;
  min_interactions?: number;
}) {
  const res = await fetch('/recommend', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...params, min_interactions: params.min_interactions ?? 5 }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function fetchMetrics() {
  const res = await fetch('/metrics');
  return res.json();
}

export async function runSimulation(params: { users: number; negatives: number; alpha: number }) {
  const res = await fetch('/simulate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function fetchCleanDemo(n = 10, offset = 0, model: '3b' | '2b' = '3b') {
  const res = await fetch(`/demo/clean?n=${n}&offset=${offset}&model=${model}`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}
