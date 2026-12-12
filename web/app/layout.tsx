import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'creditlens · explainable credit scoring',
  description: 'Credit decisions with SHAP reason codes, recourse, fairness audit and a shadow-scoring model registry',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
