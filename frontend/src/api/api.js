import axios from "axios";

const API_BASE = process.env.REACT_APP_API_URL || "http://localhost:5000/api";

const api = axios.create({
  baseURL: API_BASE,
  timeout: 120000, // 2 min pour les opérations longues
});

// ---------- STATUS ----------
export const getStatus = () => api.get("/status").then((r) => r.data);

// ---------- DATA ----------
export const uploadFile = (file) => {
  const formData = new FormData();
  formData.append("file", file);
  return api.post("/upload", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  }).then((r) => r.data);
};

export const getExploration = () =>
  api.get("/data/exploration").then((r) => r.data);

export const getEDA = () => api.get("/data/eda").then((r) => r.data);

// ---------- PREPROCESSING ----------
export const preprocess = (useSmote = true) =>
  api.post("/preprocess", { use_smote: useSmote }).then((r) => r.data);

// ---------- GMM ----------
export const trainGMM = () => api.post("/train-gmm").then((r) => r.data);

export const getGMMResults = () =>
  api.get("/gmm-results").then((r) => r.data);

export const getGMMInfo = () => api.get("/gmm-info").then((r) => r.data);

// ---------- COMPARISON ----------
export const compareModels = (models) =>
  api.post("/compare-models", { models }).then((r) => r.data);

// ---------- REPORT ----------
export const getReport = () => api.get("/report").then((r) => r.data);

// ---------- PREDICTION ----------
export const predict = (clientData) =>
  api.post("/predict", clientData).then((r) => r.data);

// ---------- RESET ----------
export const resetApp = () => api.post("/reset").then((r) => r.data);

export default api;
