import { useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { apiClient } from "./api/client";
import { Layout } from "./components/Layout";
import { ErrorAnalysisPage } from "./pages/ErrorAnalysisPage";
import { ForecastPage } from "./pages/ForecastPage";
import { HistoryPage } from "./pages/HistoryPage";
import { MethodologyPage } from "./pages/MethodologyPage";
import { ModelsPage } from "./pages/ModelsPage";
import { OverviewPage } from "./pages/OverviewPage";
import type { HealthResponse } from "./types/api";

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    let active = true;
    apiClient
      .getHealth()
      .then((res) => {
        if (active) setHealth(res);
      })
      .catch(() => {
        // Leave health null if backend offline; pages render explicit error alerts
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <BrowserRouter>
      <Layout health={health}>
        <Routes>
          <Route path="/" element={<OverviewPage health={health} />} />
          <Route path="/forecast" element={<ForecastPage />} />
          <Route path="/models" element={<ModelsPage />} />
          <Route path="/errors" element={<ErrorAnalysisPage />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/methodology" element={<MethodologyPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  );
}
