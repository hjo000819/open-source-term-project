"""ColorPick Streamlit interface.

프로젝트: 이미지 색상 팔레트 추출기
개발자: 조현주
"""
# CSV 내보내기 및 팔레트 이미지 저장 기능
import csv
import io
import streamlit as st
from PIL import Image
from colorpick.palette import extract_palette, palette_png, extract_all_color_groups

st.set_page_config(page_title='ColorPick', page_icon='🎨', layout='wide')
st.title('🎨 ColorPick')
st.caption('OpenCV 기반 이미지 색상 팔레트 추출기')
file = st.file_uploader('분석할 이미지를 선택하세요', type=['jpg', 'jpeg', 'png', 'webp'])
mode = st.radio('분석 방식', ['전체 색상 계열 자동 분석 (추천)', '대표 색상 K-Means'], horizontal=True)
if mode == '대표 색상 K-Means':
    count = st.slider('추출할 대표 색상 수', min_value=2, max_value=10, value=5)
if file is None:
    st.info('이미지를 업로드하면 색상 분석 결과가 여기에 표시됩니다.')
else:
    try:
        image = Image.open(file)
        image.load()
        if image.width * image.height > 40_000_000:
            st.error('이미지 크기가 너무 큽니다. 4천만 픽셀 이하 이미지를 사용하세요.')
            st.stop()
        colors = extract_all_color_groups(image) if mode.startswith('전체') else extract_palette(image, count)
    except Exception as exc:
        st.error(f'이미지를 분석하지 못했습니다: {exc}')
        st.stop()
    left, right = st.columns([3, 2])
    with left:
        st.subheader('원본 이미지')
        st.image(image, use_container_width=True)
    with right:
        st.subheader(f'추출된 색상 ({len(colors)}개)')
        for item in colors:
            a, b = st.columns([1, 3])
            with a:
                st.markdown(f'<div style="background:{item["hex"]};height:43px;border-radius:8px;border:1px solid #ddd"></div>', unsafe_allow_html=True)
            with b:
                st.write(f'**{item["hex"]}** · RGB {item["rgb"]} · {item["percent"]:.2f}%')
    st.subheader('팔레트 미리보기')
    png = palette_png(colors, width=max(900, len(colors) * 115))
    st.image(png, use_container_width=True)
    st.download_button('팔레트 PNG 다운로드', png, 'colorpick_palette.png', 'image/png')
    csv_buffer = io.StringIO()
    writer = csv.writer(csv_buffer)
    writer.writerow(['HEX', 'R', 'G', 'B', 'Percent'])
    for item in colors:
        writer.writerow([item['hex'], *item['rgb'], item['percent']])
    st.download_button('색상 데이터 CSV 다운로드', csv_buffer.getvalue().encode('utf-8-sig'), 'colorpick_colors.csv', 'text/csv')
    st.caption('색상 비율은 축소된 이미지의 픽셀을 기준으로 한 근삿값입니다. 자동 분석은 비슷한 색상을 그룹으로 묶으며 극소량(0.08% 미만)의 색상은 제외합니다.')
