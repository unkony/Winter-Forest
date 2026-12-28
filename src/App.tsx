import { useEffect, useRef } from 'react';
import { mountWinterForest } from './forest/engine';

export default function App() {
  const mountRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;
    const handle = mountWinterForest(container);
    return () => {
      handle.dispose();
    };
  }, []);

  return (
    <div
      ref={mountRef}
      className="fixed inset-0 h-full w-full overflow-hidden bg-[#162233]"
    />
  );
}
