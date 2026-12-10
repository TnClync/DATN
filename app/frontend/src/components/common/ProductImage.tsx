import React, { useEffect, useMemo, useState } from 'react';
import { Package } from 'lucide-react';
import type { Product } from '../../types';

interface ProductImageProps {
  item: Product;
  className?: string;
  iconClassName?: string;
}

export const ProductImage: React.FC<ProductImageProps> = ({
  item,
  className = 'w-full h-full object-contain p-2',
  iconClassName = 'h-12 w-12 text-slate-300',
}) => {
  const urls = useMemo(() => {
    const list: string[] = [];
    const add = (u?: string) => {
      const s = (u || '').trim();
      if (s && !list.includes(s)) list.push(s);
    };

    if (item.image_url) add(item.image_url);
    if (item.imageURL) {
      const m = item.imageURL.match(/https?:\/\/[^\s'",|\]]+/);
      if (m) {
        const orig = m[0].replace(/^http:\/\//, 'https://');
        if (orig.includes('images/I/')) {
          add(orig.replace(/\._[^/]+_\.(jpg|jpeg|png|webp)$/i, '._SL500_.$1'));
        }
        add(orig);
      }
    }

    const asin = (item.asin || '').trim();
    if (asin && (asin.length === 10 || (asin.length >= 8 && !/^\d+$/.test(asin)))) {
      add(`https://images-na.ssl-images-amazon.com/images/P/${asin}.01._SCLZZZZZZZ_.jpg`);
    }
    if (/^[0-9]{9}[0-9X]$/i.test(asin)) {
      add(`https://covers.openlibrary.org/b/isbn/${asin}-M.jpg?default=false`);
    }
    return list;
  }, [item.item_idx, item.asin, item.image_url, item.imageURL]);

  const [idx, setIdx] = useState(0);

  useEffect(() => {
    setIdx(0);
  }, [item.item_idx, urls]);

  const currentUrl = urls[idx];
  if (!currentUrl) {
    return <Package className={iconClassName} />;
  }

  return (
    <img
      src={currentUrl}
      alt={item.title || `Item ${item.item_idx}`}
      loading="lazy"
      referrerPolicy="no-referrer"
      className={className}
      onError={() => setIdx((prev) => prev + 1)}
      onLoad={(e) => {
        // Amazon returns a 1x1 transparent GIF when no cover exists for an ASIN
        if (e.currentTarget.naturalWidth <= 2 || e.currentTarget.naturalHeight <= 2) {
          setIdx((prev) => prev + 1);
        }
      }}
    />
  );
};
