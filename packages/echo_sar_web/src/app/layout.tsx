import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ECHO-SAR | Sentinel-1 Flood Analytics Workbench",
  description: "Reproducible SAR geospatial analytics and flood extent mapping platform.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
